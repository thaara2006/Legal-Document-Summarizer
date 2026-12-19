import hashlib
import io
import os
import re
import secrets
import smtplib
import sqlite3
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from functools import wraps
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, jsonify, request, session
from flask_cors import CORS

import database

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Preserve the existing DistilBART summarization pipeline untouched.
from legal_summarizer import generate_summary

from rag_chatbot import (
    GeminiServiceError,
    answer_question,
    build_document_index,
)


app = Flask(__name__)

app.config["SECRET_KEY"] = os.environ.get(
    "FLASK_SECRET_KEY",
    "legal-summarizer-local-development-key-change-this",
)
app.config["SESSION_COOKIE_NAME"] = "legdoc_session"
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"] = (
    os.environ.get("FLASK_SESSION_COOKIE_SECURE", "false").lower() == "true"
)
app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(days=7)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB request limit

CORS(
    app,
    supports_credentials=True,
    origins=[
        re.compile(r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$"),
    ],
)

# Ensure database tables & migrations are ready even when started via `flask run`.
database.migrate_database()

# --------------------------------------------------
# Temporary in-memory, session-isolated document store
# --------------------------------------------------
# Never persisted to SQLite or disk; cleared on logout, removal, or TTL expiry.
DOC_TTL_SECONDS = int(os.environ.get("TEMP_DOCUMENT_TTL_SECONDS", "7200"))
MAX_DOCUMENT_CHARS = 200_000
_TEMP_DOCUMENTS = {}
_TEMP_DOC_LOCK = threading.Lock()


def _purge_expired_temp_docs_locked():
    now = time.time()
    expired_tokens = [
        token
        for token, entry in _TEMP_DOCUMENTS.items()
        if entry["expires_at"] <= now
    ]
    for token in expired_tokens:
        _TEMP_DOCUMENTS.pop(token, None)


def _store_temp_document(user_id, document_name, text, existing_token=None):
    if not (text or "").strip():
        raise ValueError("No readable text was found in the document.")

    new_token = secrets.token_urlsafe(24)
    with _TEMP_DOC_LOCK:
        _purge_expired_temp_docs_locked()
        if existing_token:
            existing = _TEMP_DOCUMENTS.get(existing_token)
            if existing and existing["user_id"] == user_id:
                _TEMP_DOCUMENTS.pop(existing_token, None)

        _TEMP_DOCUMENTS[new_token] = {
            "user_id": user_id,
            "document_name": document_name,
            "text": text,
            "rag_index": None,
            "char_count": len(text),
            "expires_at": time.time() + DOC_TTL_SECONDS,
        }
    return new_token


def _get_or_build_rag_index(entry):
    """Build and cache the in-memory FAISS index on first chatbot question."""
    if entry.get("rag_index") is None:
        entry["rag_index"] = build_document_index(entry["text"])
    return entry["rag_index"]


def _get_temp_document(doc_token, user_id):
    if not doc_token:
        return None, "missing"

    with _TEMP_DOC_LOCK:
        _purge_expired_temp_docs_locked()
        entry = _TEMP_DOCUMENTS.get(doc_token)
        if entry is None:
            return None, "missing"
        if entry["user_id"] != user_id:
            return None, "forbidden"
        entry["expires_at"] = time.time() + DOC_TTL_SECONDS
        return entry, "ok"


def _clear_temp_document(doc_token=None, user_id=None):
    with _TEMP_DOC_LOCK:
        _purge_expired_temp_docs_locked()
        if doc_token:
            entry = _TEMP_DOCUMENTS.get(doc_token)
            if entry and (user_id is None or entry["user_id"] == user_id):
                _TEMP_DOCUMENTS.pop(doc_token, None)
        elif user_id is not None:
            owned_tokens = [
                token
                for token, entry in _TEMP_DOCUMENTS.items()
                if entry["user_id"] == user_id
            ]
            for token in owned_tokens:
                _TEMP_DOCUMENTS.pop(token, None)


# --------------------------------------------------
# Auth & utility helpers
# --------------------------------------------------

def login_required(function):
    """Require a valid logged-in session for an API endpoint."""
    @wraps(function)
    def wrapper(*args, **kwargs):
        user_id = session.get("user_id")

        if not user_id:
            return jsonify({"error": "Please log in to continue."}), 401

        return function(*args, **kwargs)

    return wrapper


def row_to_dict(row):
    """Convert a SQLite row into a JSON-serializable dictionary."""
    if row is None:
        return None
    return dict(row)


def _hash_reset_token(raw_token):
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def _get_smtp_config():
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    host = (os.environ.get("SMTP_HOST") or "").strip()
    port_raw = (os.environ.get("SMTP_PORT") or "587").strip()
    username = (os.environ.get("SMTP_USERNAME") or "").strip()
    password = os.environ.get("SMTP_PASSWORD") or ""
    from_email = (os.environ.get("SMTP_FROM_EMAIL") or username).strip()
    use_tls = (os.environ.get("SMTP_USE_TLS") or "true").strip().lower() == "true"
    use_ssl = (os.environ.get("SMTP_USE_SSL") or "false").strip().lower() == "true"
    frontend_url = (
        os.environ.get("FRONTEND_URL") or "http://localhost:5173"
    ).strip().rstrip("/")

    try:
        port = int(port_raw)
    except ValueError:
        port = 587

    is_configured = bool(host and from_email and (not username or password))
    return {
        "configured": is_configured,
        "host": host,
        "port": port,
        "username": username,
        "password": password,
        "from_email": from_email,
        "use_tls": use_tls,
        "use_ssl": use_ssl,
        "frontend_url": frontend_url,
    }


def _send_reset_email(smtp_config, recipient_email, username, reset_link):
    message = EmailMessage()
    message["Subject"] = "Reset your Legal Document Summarizer password"
    message["From"] = smtp_config["from_email"]
    message["To"] = recipient_email
    message.set_content(
        f"Hello {username or 'User'},\n\n"
        "We received a request to reset the password for your Legal Document "
        "Summarizer account.\n\n"
        f"Reset your password using this link (valid for 30 minutes):\n{reset_link}\n\n"
        "If you did not request a password reset, you can safely ignore this email.\n"
    )

    if smtp_config["use_ssl"]:
        with smtplib.SMTP_SSL(
            smtp_config["host"],
            smtp_config["port"],
            timeout=15,
        ) as server:
            if smtp_config["username"]:
                server.login(smtp_config["username"], smtp_config["password"])
            server.send_message(message)
    else:
        with smtplib.SMTP(
            smtp_config["host"],
            smtp_config["port"],
            timeout=15,
        ) as server:
            server.ehlo()
            if smtp_config["use_tls"]:
                server.starttls()
                server.ehlo()
            if smtp_config["username"]:
                server.login(smtp_config["username"], smtp_config["password"])
            server.send_message(message)


def get_pdf_text(file_storage):
    """Extract text from an uploaded PDF strictly in memory (no disk storage)."""
    try:
        from pypdf import PdfReader
    except ImportError:
        try:
            from PyPDF2 import PdfReader
        except ImportError as exc:
            raise RuntimeError(
                "PDF support is unavailable. Install pypdf using 'pip install pypdf'."
            ) from exc

    pdf_bytes = file_storage.read()
    if not pdf_bytes:
        raise ValueError("The uploaded PDF file is empty.")

    buffer = io.BytesIO(pdf_bytes)
    try:
        reader = PdfReader(buffer)

        if reader.is_encrypted:
            try:
                decrypt_result = reader.decrypt("")
                if decrypt_result == 0:
                    raise ValueError(
                        "This PDF is password-protected and could not be opened."
                    )
            except Exception as exc:
                raise ValueError(
                    "This PDF is password-protected and could not be opened."
                ) from exc

        extracted_pages = []
        for page in reader.pages:
            extracted_pages.append(page.extract_text() or "")

        text = "\n".join(extracted_pages).strip()
        if not text:
            raise ValueError(
                "No readable text was found in this PDF. "
                "Scanned PDFs may require OCR before summarization."
            )
        return text
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(
            "Could not read this PDF file. Please verify it is a valid, uncorrupted PDF."
        ) from exc
    finally:
        buffer.close()
        del pdf_bytes


@app.errorhandler(413)
def request_too_large(_error):
    return jsonify({
        "error": "The uploaded file or request exceeds the 25 MB size limit."
    }), 413


# --------------------------------------------------
# Routes
# --------------------------------------------------

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "message": "API is running."}), 200


@app.route("/api/signup", methods=["POST"])
def signup():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({
            "error": "Invalid request payload. Expected JSON signup details."
        }), 400

    username = str(data.get("username") or "").strip()
    email = str(data.get("email") or "").strip().lower()
    password = str(data.get("password") or "")

    missing = []
    if not username:
        missing.append("username")
    if not email:
        missing.append("email")
    if not password:
        missing.append("password")

    if missing:
        return jsonify({
            "error": f"Missing required fields: {', '.join(missing)}."
        }), 400

    if "@" not in email or "." not in email.split("@")[-1]:
        return jsonify({
            "error": "Please enter a valid email address."
        }), 400

    if len(password) < 6:
        return jsonify({
            "error": "Password must contain at least 6 characters."
        }), 400

    try:
        if database.username_exists(username):
            return jsonify({
                "error": "This username is already taken. Please choose a different username."
            }), 409

        if database.get_user_by_email(email) is not None:
            return jsonify({
                "error": "This email address is already registered. Please sign in or reset your password."
            }), 409

        user_id = database.create_user(username, email, password)

        session.clear()
        session.permanent = True
        session["user_id"] = user_id
        session["username"] = username

        return jsonify({
            "message": "Account created successfully.",
            "user": {
                "id": user_id,
                "username": username,
                "email": email,
            },
        }), 201

    except sqlite3.IntegrityError as exc:
        app.logger.warning("Signup integrity conflict: %s", exc)
        if database.get_user_by_email(email) is not None:
            return jsonify({
                "error": "This email address is already registered. Please sign in or reset your password."
            }), 409
        return jsonify({
            "error": "This username is already taken. Please choose a different username."
        }), 409

    except sqlite3.Error:
        app.logger.exception("Database error during signup")
        return jsonify({
            "error": "A database error occurred while creating your account. Please try again."
        }), 500

    except Exception:
        app.logger.exception("Unexpected error during signup")
        return jsonify({
            "error": "Unexpected server error during account creation. Please try again."
        }), 500


@app.route("/api/login", methods=["POST"])
def login():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({
            "error": "Invalid request payload. Expected JSON login credentials."
        }), 400

    username_or_email = str(
        data.get("username") if data.get("username") is not None else data.get("email") or ""
    ).strip()
    password = str(data.get("password") or "")

    if not username_or_email and not password:
        return jsonify({
            "error": "Username or email and password are required."
        }), 400
    if not username_or_email:
        return jsonify({
            "error": "Please enter your username or email address."
        }), 400
    if not password:
        return jsonify({
            "error": "Please enter your password."
        }), 400

    try:
        user = database.get_user_by_username(username_or_email)
        if user is None:
            user = database.get_user_by_email(username_or_email.lower())
    except sqlite3.Error:
        app.logger.exception("Database error during login lookup")
        return jsonify({
            "error": "A database error occurred while verifying your account. Please try again."
        }), 500

    if user is None or not database.verify_password(user, password):
        app.logger.info("Failed login attempt for identifier %r", username_or_email)
        return jsonify({
            "error": "Incorrect username/email or password."
        }), 401

    resolved_username = user["username"] or user["name"]
    session.clear()
    session.permanent = True
    session["user_id"] = user["id"]
    session["username"] = resolved_username

    return jsonify({
        "message": "Login successful.",
        "user": {
            "id": user["id"],
            "username": resolved_username,
            "email": user["email"],
        },
    }), 200


@app.route("/api/logout", methods=["POST"])
def logout():
    _clear_temp_document(
        doc_token=session.get("doc_token"),
        user_id=session.get("user_id"),
    )
    session.clear()
    return jsonify({"message": "Logged out successfully."}), 200


@app.route("/api/me", methods=["GET"])
@login_required
def current_user():
    user = database.get_user_by_id(session["user_id"])

    if user is None:
        session.clear()
        return jsonify({"error": "User account was not found."}), 401

    return jsonify({
        "user": {
            "id": user["id"],
            "username": user["username"] or user["name"],
            "email": user["email"],
        }
    }), 200


@app.route("/api/forgot-password", methods=["POST"])
def forgot_password():
    data = request.get_json(silent=True) or {}
    email = str(data.get("email", "")).strip().lower()

    if not email or "@" not in email:
        return jsonify({
            "error": "Please enter a valid email address."
        }), 400

    smtp_config = _get_smtp_config()
    if not smtp_config["configured"]:
        return jsonify({
            "error": "Password reset email delivery is not configured on the server.",
            "email_configured": False,
            "setup_instructions": (
                "Configure SMTP_HOST, SMTP_PORT, SMTP_USERNAME, SMTP_PASSWORD, "
                "SMTP_FROM_EMAIL, and FRONTEND_URL in the project-root .env file "
                "and restart the Flask backend to send password reset emails."
            ),
        }), 503

    user = database.get_user_by_email(email)

    if user is not None:
        raw_token = secrets.token_urlsafe(32)
        token_hash = _hash_reset_token(raw_token)
        expires_at = (
            datetime.now(timezone.utc) + timedelta(minutes=30)
        ).isoformat()

        database.create_password_reset_token(
            user_id=user["id"],
            token_hash=token_hash,
            expires_at_iso=expires_at,
        )

        reset_link = f"{smtp_config['frontend_url']}/?reset_token={raw_token}"
        try:
            _send_reset_email(
                smtp_config=smtp_config,
                recipient_email=user["email"],
                username=user["username"] or user["name"],
                reset_link=reset_link,
            )
        except Exception:
            app.logger.exception("Failed to send password reset email")
            return jsonify({
                "error": (
                    "Could not send the password reset email due to an SMTP error. "
                    "Please verify the SMTP settings in .env."
                ),
                "email_configured": True,
            }), 502

    # Generic response prevents email enumeration.
    return jsonify({
        "message": (
            "If an account with that email address exists, password reset "
            "instructions have been sent."
        ),
        "email_configured": True,
    }), 200


@app.route("/api/reset-password/validate", methods=["GET"])
def validate_reset_token():
    raw_token = str(request.args.get("token", "")).strip()
    if not raw_token:
        return jsonify({
            "valid": False,
            "error": "Reset token is required.",
        }), 400

    token_row = database.get_valid_password_reset_token(
        _hash_reset_token(raw_token)
    )
    if token_row is None:
        return jsonify({
            "valid": False,
            "error": "This password reset link is invalid, expired, or has already been used.",
        }), 400

    return jsonify({"valid": True}), 200


@app.route("/api/reset-password", methods=["POST"])
def reset_password():
    data = request.get_json(silent=True) or {}
    raw_token = str(data.get("token", "")).strip()
    new_password = str(data.get("password", ""))
    confirm_password = str(data.get("confirm_password", new_password))

    if not raw_token:
        return jsonify({"error": "Reset token is required."}), 400

    if len(new_password) < 6:
        return jsonify({
            "error": "New password must contain at least 6 characters."
        }), 400

    if new_password != confirm_password:
        return jsonify({
            "error": "Passwords do not match."
        }), 400

    updated = database.consume_password_reset_token_and_update_password(
        token_hash=_hash_reset_token(raw_token),
        new_password=new_password,
    )

    if not updated:
        return jsonify({
            "error": "This password reset link is invalid, expired, or has already been used."
        }), 400

    return jsonify({
        "message": "Your password has been reset successfully. Please sign in."
    }), 200


@app.route("/api/document/extract", methods=["POST"])
@login_required
def extract_document():
    """
    Extract uploaded PDF text in backend memory and create a temporary,
    session-isolated RAG context without storing anything in SQLite or disk.
    """
    user_id = session["user_id"]

    try:
        if "file" in request.files and request.files["file"].filename:
            uploaded_file = request.files["file"]
            document_name = Path(uploaded_file.filename).name

            if not document_name.lower().endswith(".pdf"):
                return jsonify({
                    "error": "Only PDF files are supported."
                }), 400

            extracted_text = get_pdf_text(uploaded_file)
        else:
            data = request.get_json(silent=True) or {}
            extracted_text = str(data.get("text", "")).strip()
            document_name = (
                str(data.get("document_name", "Untitled document")).strip()
                or "Untitled document"
            )

        if not extracted_text:
            return jsonify({
                "error": "No readable text was found in this document."
            }), 400

        if len(extracted_text) > MAX_DOCUMENT_CHARS:
            return jsonify({
                "error": (
                    "The document exceeds the 200,000-character limit. "
                    "Please upload a shorter document or split it into sections."
                )
            }), 413

        doc_token = _store_temp_document(
            user_id=user_id,
            document_name=document_name,
            text=extracted_text,
            existing_token=session.get("doc_token"),
        )
        session["doc_token"] = doc_token

        return jsonify({
            "message": "Document extracted temporarily in memory.",
            "extracted": True,
            "doc_token": doc_token,
            "document_name": document_name,
            "char_count": len(extracted_text),
        }), 200

    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except RuntimeError as exc:
        app.logger.exception("Document extraction failed")
        return jsonify({"error": str(exc)}), 500
    except Exception:
        app.logger.exception("Unexpected error during document extraction")
        return jsonify({
            "error": "Could not extract text from the uploaded document."
        }), 500


@app.route("/api/document/clear", methods=["POST"])
@login_required
def clear_document():
    """Clear the active temporary document and FAISS context from memory."""
    doc_token = session.pop("doc_token", None)
    _clear_temp_document(doc_token=doc_token, user_id=session["user_id"])
    return jsonify({"message": "Temporary document context cleared."}), 200


@app.route("/api/summarize", methods=["POST"])
@login_required
def summarize():
    user_id = session["user_id"]
    document_name = "Untitled document"
    original_text = ""
    doc_token = None

    try:
        if "file" in request.files and request.files["file"].filename:
            uploaded_file = request.files["file"]
            document_name = Path(uploaded_file.filename).name

            if not document_name.lower().endswith(".pdf"):
                return jsonify({
                    "error": "Only PDF files are supported."
                }), 400

            original_text = get_pdf_text(uploaded_file)

        else:
            data = request.get_json(silent=True) or {}
            requested_token = str(data.get("doc_token", "")).strip()
            pasted_text = str(
                data.get("text", data.get("original_text", ""))
            ).strip()
            document_name = (
                str(data.get("document_name", "Untitled document")).strip()
                or "Untitled document"
            )

            if requested_token and not pasted_text:
                entry, status = _get_temp_document(requested_token, user_id)
                if status == "forbidden":
                    return jsonify({
                        "error": "You do not have permission to access this document."
                    }), 403
                if status != "ok":
                    return jsonify({
                        "error": "Your temporary document session expired. Please re-upload the document."
                    }), 400
                original_text = entry["text"]
                if document_name == "Untitled document" and entry["document_name"]:
                    document_name = entry["document_name"]
                doc_token = requested_token
            else:
                original_text = pasted_text

        if not original_text:
            return jsonify({
                "error": "Please provide document text or upload a valid PDF."
            }), 400

        if len(original_text) > MAX_DOCUMENT_CHARS:
            return jsonify({
                "error": (
                    "The document is too large. Please use a shorter "
                    "document or split it into sections."
                )
            }), 413

        # Ensure temporary in-memory RAG context exists for this session.
        if not doc_token:
            doc_token = _store_temp_document(
                user_id=user_id,
                document_name=document_name,
                text=original_text,
                existing_token=session.get("doc_token"),
            )
            session["doc_token"] = doc_token

        # Call existing untouched DistilBART summarizer.
        result = generate_summary(original_text)

        if isinstance(result, dict):
            summary_text = (
                result.get("summary")
                or result.get("summary_text")
                or result.get("generated_text")
                or ""
            )
        else:
            summary_text = str(result) if result is not None else ""

        summary_text = summary_text.strip()

        if not summary_text:
            app.logger.error(
                "The summarization function returned an empty result."
            )
            return jsonify({
                "error": "The model did not generate a summary."
            }), 500

        # Privacy requirement: store ONLY metadata and summary, NEVER original_text.
        summary_id = database.save_summary(
            user_id=user_id,
            document_name=document_name,
            summary_text=summary_text,
        )

        return jsonify({
            "message": "Summary generated successfully.",
            "summary": summary_text,
            "summary_text": summary_text,
            "summary_id": summary_id,
            "document_name": document_name,
            "doc_token": doc_token,
            "char_count": len(original_text),
        }), 200

    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    except RuntimeError as exc:
        app.logger.exception("Document processing failed")
        return jsonify({"error": str(exc)}), 500

    except Exception:
        app.logger.exception("Summary generation failed")
        return jsonify({
            "error": (
                "Summary generation failed. Check the Flask terminal "
                "for the detailed error message."
            )
        }), 500


@app.route("/api/history", methods=["GET"])
@login_required
def history():
    try:
        summaries = database.get_summaries_by_user(
            session["user_id"]
        )

        return jsonify({
            "summaries": [
                row_to_dict(summary) for summary in summaries
            ]
        }), 200

    except Exception:
        app.logger.exception("Could not load summary history")
        return jsonify({
            "error": "Could not load summary history."
        }), 500


@app.route("/api/history/<int:summary_id>", methods=["GET"])
@login_required
def get_history_item(summary_id):
    try:
        summary = database.get_summary_by_id(
            summary_id,
            session["user_id"],
        )

        if summary is None:
            return jsonify({
                "error": "Summary not found."
            }), 404

        return jsonify({"summary": row_to_dict(summary)}), 200

    except Exception:
        app.logger.exception("Could not open saved summary")
        return jsonify({
            "error": "Could not open the saved summary."
        }), 500


@app.route("/api/history/<int:summary_id>", methods=["DELETE"])
@login_required
def delete_history_item(summary_id):
    try:
        deleted = database.delete_summary(
            summary_id,
            session["user_id"],
        )

        if not deleted:
            return jsonify({
                "error": "Summary not found."
            }), 404

        return jsonify({
            "message": "Summary deleted successfully."
        }), 200

    except Exception:
        app.logger.exception("Could not delete saved summary")
        return jsonify({
            "error": "Could not delete the saved summary."
        }), 500


@app.route("/api/chat", methods=["POST"])
@login_required
def chat():
    """
    Answer a question using FAISS retrieval on the user's temporary,
    session-isolated document context and the Google Gemini API.
    """
    user_id = session["user_id"]
    data = request.get_json(silent=True) or {}

    question = str(data.get("question", "")).strip()
    history_messages = data.get("history", [])
    doc_token = str(data.get("doc_token") or "").strip()
    document_text = str(
        data.get("document_text", data.get("original_text", ""))
    ).strip()

    if not question:
        return jsonify({"error": "Please enter a question."}), 400

    if not isinstance(history_messages, list):
        history_messages = []

    rag_index = None

    if doc_token:
        entry, status = _get_temp_document(doc_token, user_id)
        if status == "forbidden":
            return jsonify({
                "error": "You do not have permission to query another user's document."
            }), 403
        if status != "ok":
            return jsonify({
                "error": "Document session expired or cleared. Please upload or paste a document again."
            }), 400
        rag_index = _get_or_build_rag_index(entry)
    elif document_text:
        if len(document_text) > MAX_DOCUMENT_CHARS:
            return jsonify({
                "error": "The document exceeds the 200,000-character limit."
            }), 413
        # Cache in temporary session memory for subsequent follow-ups
        new_token = _store_temp_document(
            user_id=user_id,
            document_name="Pasted document",
            text=document_text,
            existing_token=session.get("doc_token"),
        )
        session["doc_token"] = new_token
        entry, _ = _get_temp_document(new_token, user_id)
        rag_index = _get_or_build_rag_index(entry)
    elif session.get("doc_token"):
        entry, status = _get_temp_document(session.get("doc_token"), user_id)
        if status == "ok":
            rag_index = _get_or_build_rag_index(entry)

    if rag_index is None and not document_text:
        return jsonify({
            "error": "Upload a PDF or paste legal document text before asking questions."
        }), 400

    try:
        result = answer_question(
            document_text=document_text,
            question=question,
            history=history_messages,
            rag_index=rag_index,
        )
        return jsonify(result), 200

    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    except GeminiServiceError as exc:
        app.logger.warning("Gemini API error (%s): %s", exc.status_code, exc.message)
        return jsonify({"error": exc.message}), exc.status_code

    except Exception:
        app.logger.exception("RAG chatbot request failed")
        return jsonify({
            "error": (
                "An unexpected error occurred while answering your question. "
                "Please try again."
            )
        }), 500


if __name__ == "__main__":
    database.init_db()
    database.migrate_database()

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True,
    )
