import { useCallback, useEffect, useRef, useState } from "react";
import axios from "axios";
import "./App.css";
import Chatbot from "./Chatbot";

const API = import.meta.env.VITE_API_URL || "/api";

const api = axios.create({
  baseURL: API,
  withCredentials: true,
  timeout: 130000,
});

function getErrorMessage(error, fallback) {
  const serverError =
    error?.response?.data?.error || error?.response?.data?.message;
  if (serverError) {
    return serverError;
  }

  if (error?.code === "ECONNABORTED") {
    return "The request timed out. Please verify the Flask backend is running and try again.";
  }

  if (!error?.response) {
    return "Cannot connect to the backend server. Please verify the Flask backend is running on port 5000.";
  }

  const status = error.response.status;
  if (status === 502 || status === 503 || status === 504) {
    return "Backend server is unavailable. Please make sure the Flask backend is running on port 5000.";
  }

  return `${fallback} (HTTP ${status})`;
}

function formatDate(value) {
  if (!value) return "";
  const date = new Date(value.replace?.(" ", "T") || value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
}

export default function App() {
  const [user, setUser] = useState(null);
  const [authMode, setAuthMode] = useState(() => {
    const params = new URLSearchParams(window.location.search);
    return params.get("reset_token") ? "reset" : "login";
  });
  const [authForm, setAuthForm] = useState({
    username: "",
    email: "",
    password: "",
  });

  // Forgot / Reset password state
  const [forgotEmail, setForgotEmail] = useState("");
  const [forgotNotice, setForgotNotice] = useState("");
  const [forgotSetupInfo, setForgotSetupInfo] = useState("");
  const [resetToken, setResetToken] = useState(() => {
    const params = new URLSearchParams(window.location.search);
    return params.get("reset_token") || "";
  });
  const [resetForm, setResetForm] = useState({
    password: "",
    confirmPassword: "",
  });
  const [resetTokenValid, setResetTokenValid] = useState(true);
  const [resetChecking, setResetChecking] = useState(false);

  // Document & summary workspace state
  const [text, setText] = useState("");
  const [file, setFile] = useState(null);
  const [docToken, setDocToken] = useState("");
  const [docCharCount, setDocCharCount] = useState(0);
  const [extracting, setExtracting] = useState(false);
  const [extractionError, setExtractionError] = useState("");
  const [documentName, setDocumentName] = useState("");
  const [summary, setSummary] = useState("");
  const [activeSummaryId, setActiveSummaryId] = useState(null);
  const [isHistoricalSummary, setIsHistoricalSummary] = useState(false);
  const [chatSessionKey, setChatSessionKey] = useState(0);
  const [history, setHistory] = useState([]);

  const [loading, setLoading] = useState(false);
  const [authChecking, setAuthChecking] = useState(true);
  const [authLoading, setAuthLoading] = useState(false);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [activeTab, setActiveTab] = useState("summarize");
  const [theme, setTheme] = useState(
    () => localStorage.getItem("legal-summarizer-theme") || "light"
  );

  const fileInputRef = useRef(null);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("legal-summarizer-theme", theme);
  }, [theme]);

  useEffect(() => {
    let cancelled = false;

    async function checkSession() {
      try {
        const response = await api.get("/me");
        if (!cancelled) {
          setUser(response.data.user);
        }
      } catch {
        if (!cancelled) {
          setUser(null);
        }
      } finally {
        if (!cancelled) {
          setAuthChecking(false);
        }
      }
    }

    checkSession();
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (authMode !== "reset" || !resetToken) return;

    let cancelled = false;

    async function verifyResetToken() {
      setResetChecking(true);
      setError("");
      try {
        await api.get("/reset-password/validate", {
          params: { token: resetToken },
        });
        if (!cancelled) {
          setResetTokenValid(true);
        }
      } catch (requestError) {
        if (!cancelled) {
          setResetTokenValid(false);
          setError(
            getErrorMessage(
              requestError,
              "This password reset link is invalid or has expired."
            )
          );
        }
      } finally {
        if (!cancelled) {
          setResetChecking(false);
        }
      }
    }

    verifyResetToken();

    return () => {
      cancelled = true;
    };
  }, [authMode, resetToken]);

  const loadHistory = useCallback(async () => {
    setHistoryLoading(true);
    try {
      const response = await api.get("/history");
      setHistory(response.data.summaries || []);
    } catch (requestError) {
      setError(
        getErrorMessage(requestError, "Could not load your summary history.")
      );
    } finally {
      setHistoryLoading(false);
    }
  }, []);

  const userId = user?.id;
  useEffect(() => {
    let cancelled = false;

    async function syncHistory() {
      if (!userId) {
        setHistory([]);
        return;
      }
      setHistoryLoading(true);
      try {
        const response = await api.get("/history");
        if (!cancelled) {
          setHistory(response.data.summaries || []);
        }
      } catch (requestError) {
        if (!cancelled) {
          setError(
            getErrorMessage(requestError, "Could not load your summary history.")
          );
        }
      } finally {
        if (!cancelled) {
          setHistoryLoading(false);
        }
      }
    }

    syncHistory();
    return () => {
      cancelled = true;
    };
  }, [userId]);

  function updateAuthField(event) {
    const { name, value } = event.target;
    setAuthForm((current) => ({ ...current, [name]: value }));
  }

  function switchAuthMode(mode) {
    setAuthMode(mode);
    setError("");
    setNotice("");
    setForgotNotice("");
    setForgotSetupInfo("");

    if (mode !== "reset" && window.location.search.includes("reset_token")) {
      window.history.replaceState({}, "", window.location.pathname);
      setResetToken("");
    }
  }

  async function handleAuthSubmit(event) {
    event.preventDefault();
    setError("");
    setNotice("");

    const trimmedUsername = authForm.username.trim();
    const trimmedEmail = authForm.email.trim();
    const rawPassword = authForm.password;

    if (authMode === "signup") {
      if (!trimmedUsername || !trimmedEmail || !rawPassword) {
        setError("Username, email address, and password are required.");
        return;
      }
      if (!trimmedEmail.includes("@") || !trimmedEmail.split("@")[1]?.includes(".")) {
        setError("Please enter a valid email address.");
        return;
      }
    } else if (!trimmedUsername || !rawPassword) {
      setError("Please enter both your username/email and password.");
      return;
    }

    if (rawPassword.length < 6) {
      setError("Password must contain at least 6 characters.");
      return;
    }

    setAuthLoading(true);

    try {
      let response;
      if (authMode === "signup") {
        response = await api.post("/signup", {
          username: trimmedUsername,
          email: trimmedEmail,
          password: rawPassword,
        });
      } else {
        response = await api.post("/login", {
          username: trimmedUsername,
          password: rawPassword,
        });
      }

      if (!response?.data?.user) {
        throw new Error("Unexpected server response: user details missing.");
      }

      // Confirm the browser stored the Flask session cookie before entering workspace.
      try {
        const meResponse = await api.get("/me");
        setUser(meResponse.data.user || response.data.user);
      } catch (sessionError) {
        if (sessionError?.response?.status === 401) {
          setError(
            "Signed in, but your browser did not retain the session cookie. Ensure cookies are enabled and access the app via http://localhost:5173."
          );
          return;
        }
        setUser(response.data.user);
      }

      setNotice(
        response.data.message ||
          (authMode === "signup"
            ? "Account created successfully."
            : "Login successful.")
      );
      setAuthForm({ username: "", email: "", password: "" });
    } catch (requestError) {
      setError(
        getErrorMessage(
          requestError,
          authMode === "signup"
            ? "Could not create your account."
            : "Could not sign in."
        )
      );
    } finally {
      setAuthLoading(false);
    }
  }

  async function handleForgotSubmit(event) {
    event.preventDefault();
    setError("");
    setNotice("");
    setForgotNotice("");
    setForgotSetupInfo("");
    setAuthLoading(true);

    try {
      const response = await api.post("/forgot-password", {
        email: forgotEmail.trim(),
      });
      setForgotNotice(
        response.data?.message ||
          "If an account with that email exists, password reset instructions have been sent."
      );
    } catch (requestError) {
      const data = requestError?.response?.data || {};
      setError(
        data.error ||
          "Could not process password reset request. Please try again."
      );
      if (data.setup_instructions) {
        setForgotSetupInfo(data.setup_instructions);
      }
    } finally {
      setAuthLoading(false);
    }
  }

  async function handleResetSubmit(event) {
    event.preventDefault();
    setError("");
    setNotice("");

    if (resetForm.password.length < 6) {
      setError("New password must contain at least 6 characters.");
      return;
    }

    if (resetForm.password !== resetForm.confirmPassword) {
      setError("Passwords do not match.");
      return;
    }

    setAuthLoading(true);
    try {
      const response = await api.post("/reset-password", {
        token: resetToken,
        password: resetForm.password,
        confirm_password: resetForm.confirmPassword,
      });

      window.history.replaceState({}, "", window.location.pathname);
      setResetToken("");
      setResetForm({ password: "", confirmPassword: "" });
      setAuthMode("login");
      setNotice(
        response.data?.message ||
          "Your password has been reset. Please sign in."
      );
    } catch (requestError) {
      setError(
        getErrorMessage(
          requestError,
          "Could not reset your password. Please request a new reset link."
        )
      );
    } finally {
      setAuthLoading(false);
    }
  }

  async function clearServerDocumentContext() {
    try {
      await api.post("/document/clear");
    } catch {
      // Ignore cleanup errors when session already expired.
    }
  }

  async function handleLogout() {
    setError("");
    setNotice("");

    try {
      await api.post("/logout");
    } catch {
      // Clear local view even if logout request fails.
    }

    setUser(null);
    setSummary("");
    setText("");
    setFile(null);
    setDocToken("");
    setDocCharCount(0);
    setExtractionError("");
    setDocumentName("");
    setActiveSummaryId(null);
    setIsHistoricalSummary(false);
    setHistory([]);
    setActiveTab("summarize");
    setChatSessionKey((prev) => prev + 1);
    if (fileInputRef.current) fileInputRef.current.value = "";
    setNotice("You have been logged out.");
  }

  async function handleFileChange(event) {
    const selectedFile = event.target.files?.[0] || null;
    setError("");
    setNotice("");
    setExtractionError("");

    if (!selectedFile) {
      return;
    }

    if (!selectedFile.name.toLowerCase().endsWith(".pdf")) {
      setFile(null);
      setDocToken("");
      setDocCharCount(0);
      setExtractionError("Only PDF files are supported.");
      setError("Please select a valid PDF file.");
      if (fileInputRef.current) fileInputRef.current.value = "";
      return;
    }

    setFile(selectedFile);
    setText("");
    setDocToken("");
    setDocCharCount(0);
    setSummary("");
    setActiveSummaryId(null);
    setIsHistoricalSummary(false);
    setDocumentName(selectedFile.name);
    setExtracting(true);

    try {
      const formData = new FormData();
      formData.append("file", selectedFile);
      const response = await api.post("/document/extract", formData);

      setDocToken(response.data.doc_token || "");
      setDocCharCount(response.data.char_count || 0);
      setDocumentName(response.data.document_name || selectedFile.name);
      setChatSessionKey((prev) => prev + 1);
      setNotice(
        `Extracted ${Number(response.data.char_count || 0).toLocaleString()} characters in temporary session memory.`
      );
    } catch (requestError) {
      const msg = getErrorMessage(
        requestError,
        "Could not extract readable text from this PDF."
      );
      setFile(null);
      setDocToken("");
      setDocCharCount(0);
      setDocumentName("");
      setExtractionError(msg);
      setError(msg);
      if (fileInputRef.current) fileInputRef.current.value = "";
    } finally {
      setExtracting(false);
    }
  }

  async function handleRemoveFile() {
    setFile(null);
    setDocToken("");
    setDocCharCount(0);
    setExtractionError("");
    if (!summary) {
      setDocumentName("");
    }
    if (fileInputRef.current) fileInputRef.current.value = "";
    setChatSessionKey((prev) => prev + 1);
    await clearServerDocumentContext();
  }

  async function handleClearInput() {
    setText("");
    setFile(null);
    setDocToken("");
    setDocCharCount(0);
    setExtractionError("");
    if (!summary) {
      setDocumentName("");
    }
    if (fileInputRef.current) fileInputRef.current.value = "";
    setChatSessionKey((prev) => prev + 1);
    await clearServerDocumentContext();
  }

  // Computed button states (Requirement 7)
  const hasValidPdfDocument = Boolean(
    file && docToken && !extracting && !extractionError
  );
  const hasValidPastedText = Boolean(!file && text.trim().length > 0);
  const hasValidDocument = hasValidPdfDocument || hasValidPastedText;
  const canGenerateSummary = hasValidDocument && !loading && !extracting;

  const hasActiveWorkspace = Boolean(
    file || docToken || text.trim() || summary || activeSummaryId
  );
  const canStartNewSummary = hasActiveWorkspace && !loading && !extracting;

  async function handleSummarize(event) {
    event.preventDefault();
    if (!canGenerateSummary) return;

    setError("");
    setNotice("");
    setSummary("");
    setActiveSummaryId(null);
    setIsHistoricalSummary(false);
    setLoading(true);

    try {
      let response;

      if (file && docToken) {
        response = await api.post("/summarize", {
          doc_token: docToken,
          document_name: documentName.trim() || file.name,
        });
      } else if (file) {
        const formData = new FormData();
        formData.append("file", file);
        response = await api.post("/summarize", formData);
      } else {
        response = await api.post("/summarize", {
          text: text.trim(),
          document_name: documentName.trim() || "Untitled document",
        });
      }

      const generatedSummary =
        response.data.summary || response.data.summary_text || "";

      setSummary(generatedSummary);
      setActiveSummaryId(response.data.summary_id || null);
      if (response.data.doc_token) {
        setDocToken(response.data.doc_token);
      }
      if (response.data.char_count) {
        setDocCharCount(response.data.char_count);
      }
      setDocumentName(
        response.data.document_name ||
          documentName ||
          file?.name ||
          "Untitled document"
      );

      setNotice(
        "Summary generated and saved to history (original document text was not stored)."
      );
      setActiveTab("summarize");
      await loadHistory();
    } catch (requestError) {
      setError(
        getErrorMessage(
          requestError,
          "Summary generation failed. Check the Flask terminal for details."
        )
      );
    } finally {
      setLoading(false);
    }
  }

  async function openHistoryItem(item) {
    setError("");
    setNotice("");

    try {
      const response = await api.get(`/history/${item.id}`);
      const saved = response.data.summary;

      await clearServerDocumentContext();

      setActiveSummaryId(saved.id);
      setDocumentName(saved.document_name || "Untitled document");
      setText("");
      setFile(null);
      setDocToken("");
      setDocCharCount(0);
      setExtractionError("");
      setSummary(saved.summary_text || "");
      setIsHistoricalSummary(true);
      setChatSessionKey((prev) => prev + 1);
      if (fileInputRef.current) fileInputRef.current.value = "";
      setActiveTab("summarize");
      setNotice("Saved summary opened.");
    } catch (requestError) {
      setError(
        getErrorMessage(requestError, "Could not open this summary.")
      );
    }
  }

  async function deleteHistoryItem(item) {
    const confirmed = window.confirm(
      `Delete the saved summary "${item.document_name || "Untitled document"}"?`
    );
    if (!confirmed) return;

    setError("");
    setNotice("");

    try {
      await api.delete(`/history/${item.id}`);
      setHistory((current) =>
        current.filter((entry) => entry.id !== item.id)
      );

      if (activeSummaryId === item.id) {
        setActiveSummaryId(null);
        setSummary("");
        setIsHistoricalSummary(false);
        if (!file && !text.trim()) {
          setDocumentName("");
        }
      }

      setNotice("Summary deleted successfully.");
    } catch (requestError) {
      setError(
        getErrorMessage(requestError, "Could not delete this summary.")
      );
    }
  }

  async function copySummary() {
    if (!summary) return;
    try {
      await navigator.clipboard.writeText(summary);
      setNotice("Summary copied to clipboard.");
      setError("");
    } catch {
      setError("Could not copy the summary. Please copy it manually.");
    }
  }

  function downloadSummary() {
    if (!summary) return;

    const blob = new Blob([summary], {
      type: "text/plain;charset=utf-8",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");

    const baseName = (documentName || "legal-summary")
      .replace(/\.[^/.]+$/, "")
      .replace(/[^\w-]+/g, "_");

    link.href = url;
    link.download = `${baseName || "legal-summary"}_summary.txt`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  }

  async function startNewSummary() {
    if (!canStartNewSummary) return;

    await clearServerDocumentContext();
    setText("");
    setFile(null);
    setDocToken("");
    setDocCharCount(0);
    setExtractionError("");
    setDocumentName("");
    setSummary("");
    setActiveSummaryId(null);
    setIsHistoricalSummary(false);
    setError("");
    setNotice("Ready for a new document.");
    setActiveTab("summarize");
    setChatSessionKey((prev) => prev + 1);
    if (fileInputRef.current) fileInputRef.current.value = "";
  }

  if (authChecking) {
    return (
      <main className="auth-checking-shell" aria-busy="true">
        <div className="loading-ring" aria-hidden="true" />
        <p>Checking session...</p>
      </main>
    );
  }

  if (!user) {
    return (
      <main className="auth-page">
        <section className="auth-brand">
          <div className="brand-mark">LS</div>
          <p className="eyebrow">LEGAL DOCUMENT ASSISTANT</p>
          <h1>Understand legal documents with clarity.</h1>
          <p className="auth-description">
            Turn lengthy legal judgments and contracts into concise summaries
            with a fine-tuned DistilBART pipeline and query them safely with a
            session-isolated RAG assistant.
          </p>

          <div className="auth-feature">
            <span>01</span>
            <div>
              <strong>DistilBART summarization</strong>
              <p>
                Structured extraction and concise summaries preserving key legal
                findings and final orders.
              </p>
            </div>
          </div>

          <div className="auth-feature">
            <span>02</span>
            <div>
              <strong>Privacy-first document handling</strong>
              <p>
                Uploaded PDFs are processed in temporary memory and are never
                permanently stored in the database.
              </p>
            </div>
          </div>

          <div className="auth-feature">
            <span>03</span>
            <div>
              <strong>Document-grounded RAG Q&amp;A</strong>
              <p>
                Ask follow-up questions backed by FAISS retrieval and passage
                citations.
              </p>
            </div>
          </div>
        </section>

        <section className="auth-panel">
          <div className="auth-card">
            <div className="mobile-brand">
              <div className="brand-mark">LS</div>
              <span>Legal Summarizer</span>
            </div>

            <p className="eyebrow">
              {authMode === "login"
                ? "WELCOME BACK"
                : authMode === "signup"
                  ? "GET STARTED"
                  : authMode === "forgot"
                    ? "ACCOUNT RECOVERY"
                    : "SET NEW PASSWORD"}
            </p>
            <h2>
              {authMode === "login"
                ? "Sign in to your account"
                : authMode === "signup"
                  ? "Create your account"
                  : authMode === "forgot"
                    ? "Forgot your password?"
                    : "Reset your password"}
            </h2>
            <p className="muted">
              {authMode === "login"
                ? "Enter your credentials to access your workspace."
                : authMode === "signup"
                  ? "Create an account to save and manage your summaries."
                  : authMode === "forgot"
                    ? "Enter your registered email address to receive a time-limited reset link."
                    : "Choose a new password for your account."}
            </p>

            {error && <div className="alert alert-error">{error}</div>}
            {forgotSetupInfo && (
              <div className="alert alert-info">
                <div>
                  <strong>SMTP setup required:</strong> {forgotSetupInfo}
                </div>
              </div>
            )}
            {notice && <div className="alert alert-success">{notice}</div>}
            {forgotNotice && (
              <div className="alert alert-success">{forgotNotice}</div>
            )}

            {authMode === "forgot" ? (
              <form onSubmit={handleForgotSubmit} className="auth-form">
                <label htmlFor="forgot-email">Registered email address</label>
                <input
                  id="forgot-email"
                  name="forgotEmail"
                  type="email"
                  value={forgotEmail}
                  onChange={(event) => setForgotEmail(event.target.value)}
                  placeholder="you@example.com"
                  autoComplete="email"
                  required
                />

                <button
                  className="button button-accent button-full"
                  type="submit"
                  disabled={authLoading}
                >
                  {authLoading ? "Sending request..." : "Send reset link"}
                </button>
              </form>
            ) : authMode === "reset" ? (
              <form onSubmit={handleResetSubmit} className="auth-form">
                <label htmlFor="reset-password">New password</label>
                <input
                  id="reset-password"
                  type="password"
                  value={resetForm.password}
                  onChange={(event) =>
                    setResetForm((curr) => ({
                      ...curr,
                      password: event.target.value,
                    }))
                  }
                  placeholder="At least 6 characters"
                  autoComplete="new-password"
                  minLength={6}
                  disabled={!resetTokenValid || resetChecking}
                  required
                />

                <label htmlFor="reset-confirm-password">
                  Confirm new password
                </label>
                <input
                  id="reset-confirm-password"
                  type="password"
                  value={resetForm.confirmPassword}
                  onChange={(event) =>
                    setResetForm((curr) => ({
                      ...curr,
                      confirmPassword: event.target.value,
                    }))
                  }
                  placeholder="Re-enter your new password"
                  autoComplete="new-password"
                  minLength={6}
                  disabled={!resetTokenValid || resetChecking}
                  required
                />

                <button
                  className="button button-accent button-full"
                  type="submit"
                  disabled={authLoading || !resetTokenValid || resetChecking}
                >
                  {resetChecking
                    ? "Validating link..."
                    : authLoading
                      ? "Updating password..."
                      : "Update password"}
                </button>
              </form>
            ) : (
              <form onSubmit={handleAuthSubmit} className="auth-form">
                <label htmlFor="username">
                  {authMode === "login" ? "Username or email" : "Username"}
                </label>
                <input
                  id="username"
                  name="username"
                  value={authForm.username}
                  onChange={updateAuthField}
                  placeholder={
                    authMode === "login"
                      ? "Enter username or email"
                      : "Choose a username"
                  }
                  autoComplete="username"
                  required
                />

                {authMode === "signup" && (
                  <>
                    <label htmlFor="email">Email address</label>
                    <input
                      id="email"
                      name="email"
                      type="email"
                      value={authForm.email}
                      onChange={updateAuthField}
                      placeholder="you@example.com"
                      autoComplete="email"
                      required
                    />
                  </>
                )}

                <div className="password-label-row">
                  <label htmlFor="password">Password</label>
                  {authMode === "login" && (
                    <button
                      type="button"
                      className="text-button forgot-link"
                      onClick={() => switchAuthMode("forgot")}
                    >
                      Forgot Password?
                    </button>
                  )}
                </div>
                <input
                  id="password"
                  name="password"
                  type="password"
                  value={authForm.password}
                  onChange={updateAuthField}
                  placeholder="At least 6 characters"
                  autoComplete={
                    authMode === "login" ? "current-password" : "new-password"
                  }
                  minLength={6}
                  required
                />

                <button
                  className="button button-accent button-full"
                  type="submit"
                  disabled={authLoading}
                >
                  {authLoading
                    ? "Please wait..."
                    : authMode === "login"
                      ? "Sign in"
                      : "Create account"}
                </button>
              </form>
            )}

            <p className="auth-switch">
              {authMode === "login" ? (
                <>
                  Don&apos;t have an account?{" "}
                  <button
                    type="button"
                    className="text-button"
                    onClick={() => switchAuthMode("signup")}
                  >
                    Sign up
                  </button>
                </>
              ) : authMode === "signup" ? (
                <>
                  Already have an account?{" "}
                  <button
                    type="button"
                    className="text-button"
                    onClick={() => switchAuthMode("login")}
                  >
                    Sign in
                  </button>
                </>
              ) : (
                <>
                  Remembered your password?{" "}
                  <button
                    type="button"
                    className="text-button"
                    onClick={() => switchAuthMode("login")}
                  >
                    Back to sign in
                  </button>
                </>
              )}
            </p>
          </div>
        </section>
      </main>
    );
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="sidebar-brand">
          <div className="brand-mark">LS</div>
          <div>
            <strong>Legal Summarizer</strong>
            <span>Academic Legal Tech</span>
          </div>
        </div>

        <div className="sidebar-section-label">WORKSPACE</div>

        <button
          type="button"
          className={`nav-item ${activeTab === "summarize" ? "active" : ""}`}
          onClick={() => setActiveTab("summarize")}
        >
          <span className="nav-icon">§</span>
          <span className="nav-label">Summarizer &amp; Q&amp;A</span>
        </button>

        <button
          type="button"
          className={`nav-item ${activeTab === "history" ? "active" : ""}`}
          onClick={() => {
            setActiveTab("history");
            loadHistory();
          }}
        >
          <span className="nav-icon">◷</span>
          <span className="nav-label">Summary history</span>
          <span className="nav-count">{history.length}</span>
        </button>

        <div className="sidebar-bottom">
          <div className="sidebar-note">
            <span className="note-icon">i</span>
            <p>
              Privacy protected: uploaded PDFs and full document text are
              processed in temporary memory only and are never saved in the
              database.
            </p>
          </div>

          <div className="user-profile">
            <div className="avatar">
              {(user.username || "U").charAt(0).toUpperCase()}
            </div>
            <div className="user-details">
              <strong>{user.username}</strong>
              <span>Signed in</span>
            </div>
            <button
              type="button"
              className="icon-button logout-button"
              onClick={handleLogout}
              title="Log out"
              aria-label="Log out"
            >
              ↪
            </button>
          </div>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div className="topbar-breadcrumbs">
            <span className="breadcrumb">Workspace</span>
            <span className="breadcrumb-separator">/</span>
            <strong>
              {activeTab === "history" ? "Summary history" : "Summarizer"}
            </strong>
          </div>

          <div className="topbar-actions">
            <button
              type="button"
              className="theme-button"
              onClick={() => setTheme(theme === "light" ? "dark" : "light")}
              title="Toggle theme"
            >
              {theme === "light" ? "☾ Dark" : "☀ Light"}
            </button>
            <button
              type="button"
              className="button button-accent button-small"
              onClick={startNewSummary}
              disabled={!canStartNewSummary}
              title={
                canStartNewSummary
                  ? "Clear current document and summary to start fresh"
                  : "Upload a document or generate a summary first"
              }
            >
              + New summary
            </button>
          </div>
        </header>

        <div className="page-content">
          {error && (
            <div className="alert alert-error global-alert" role="alert">
              <span>{error}</span>
              <button
                type="button"
                onClick={() => setError("")}
                aria-label="Dismiss error"
              >
                ×
              </button>
            </div>
          )}

          {notice && (
            <div className="alert alert-success global-alert" role="status">
              <span>{notice}</span>
              <button
                type="button"
                onClick={() => setNotice("")}
                aria-label="Dismiss notice"
              >
                ×
              </button>
            </div>
          )}

          {activeTab === "summarize" ? (
            <>
              <section className="page-heading">
                <div>
                  <p className="eyebrow">LEGAL DOCUMENT WORKSPACE</p>
                  <h1>Make legal text easier to understand.</h1>
                  <p className="page-subtitle">
                    Upload a PDF or paste legal text to generate a concise
                    DistilBART summary and ask document-grounded questions using
                    our FAISS + Gemini assistant.
                  </p>
                </div>
                <div className="heading-decoration" aria-hidden="true">
                  §
                </div>
              </section>

              <form onSubmit={handleSummarize}>
                <section className="workspace-grid">
                  <div className="panel input-panel">
                    <div className="panel-heading">
                      <div>
                        <span className="step-label">STEP 01</span>
                        <h2>Your document</h2>
                      </div>
                      <span className="panel-icon" aria-hidden="true">
                        ↧
                      </span>
                    </div>

                    <label className="field-label" htmlFor="document-name">
                      Document name{" "}
                      <span className="optional">(optional)</span>
                    </label>
                    <input
                      id="document-name"
                      className="text-input"
                      value={documentName}
                      onChange={(event) => setDocumentName(event.target.value)}
                      placeholder="e.g. Civil appeal judgment"
                    />

                    <label className="field-label" htmlFor="legal-text">
                      Paste legal text
                    </label>
                    <textarea
                      id="legal-text"
                      className="legal-textarea"
                      value={text}
                      onChange={(event) => {
                        const value = event.target.value;
                        setText(value);
                        setExtractionError("");
                        if (value && file) {
                          setFile(null);
                          setDocToken("");
                          setDocCharCount(0);
                          if (fileInputRef.current) {
                            fileInputRef.current.value = "";
                          }
                        }
                      }}
                      placeholder="Paste the judgment, case details, or legal document text here..."
                      disabled={Boolean(file) || extracting}
                    />

                    <div className="input-divider">
                      <span>OR UPLOAD A PDF DOCUMENT</span>
                    </div>

                    <label
                      className={`upload-area ${extracting ? "extracting" : ""} ${
                        hasValidPdfDocument ? "ready" : ""
                      }`}
                    >
                      <input
                        ref={fileInputRef}
                        type="file"
                        accept=".pdf,application/pdf"
                        onChange={handleFileChange}
                        disabled={loading || extracting}
                      />
                      <span className="upload-icon" aria-hidden="true">
                        {extracting ? "⋯" : hasValidPdfDocument ? "✓" : "↑"}
                      </span>
                      <strong>
                        {extracting
                          ? `Extracting ${file?.name || "PDF"}...`
                          : file
                            ? file.name
                            : "Choose a PDF file"}
                      </strong>
                      <span>
                        {extracting
                          ? "Reading text into temporary memory..."
                          : file
                            ? `${(file.size / 1024 / 1024).toFixed(2)} MB · ${docCharCount.toLocaleString()} characters extracted`
                            : "Processed in memory only — never saved to disk"}
                      </span>
                    </label>

                    {file && (
                      <button
                        className="text-button remove-file"
                        type="button"
                        onClick={handleRemoveFile}
                        disabled={loading || extracting}
                      >
                        Remove selected file
                      </button>
                    )}

                    <div className="input-footer">
                      <span>
                        {file
                          ? `${docCharCount.toLocaleString()} extracted characters`
                          : `${text.length.toLocaleString()} characters`}
                      </span>
                      <button
                        type="button"
                        className="text-button"
                        onClick={handleClearInput}
                        disabled={
                          loading || extracting || (!text && !file && !docToken)
                        }
                      >
                        Clear input
                      </button>
                    </div>

                    <button
                      className="button button-accent button-full generate-button"
                      type="submit"
                      disabled={!canGenerateSummary}
                    >
                      {extracting ? (
                        <>
                          <span className="spinner spinner-dark" />
                          Extracting PDF text...
                        </>
                      ) : loading ? (
                        <>
                          <span className="spinner spinner-dark" />
                          Generating summary...
                        </>
                      ) : (
                        <>
                          ✦ Generate summary <span>→</span>
                        </>
                      )}
                    </button>

                    <p className="privacy-note">
                      Only the filename and generated summary are saved to your
                      history. Original documents are discarded.
                    </p>
                  </div>

                  <div className="panel output-panel">
                    <div className="panel-heading">
                      <div>
                        <span className="step-label">STEP 02</span>
                        <h2>Generated summary</h2>
                      </div>
                      {summary && (
                        <span className="status-pill">Completed</span>
                      )}
                    </div>

                    {loading ? (
                      <div className="empty-summary">
                        <div className="loading-ring" aria-hidden="true" />
                        <h3>Generating legal summary...</h3>
                        <p>
                          Running the DistilBART summarization pipeline on your
                          document. This may take a few seconds.
                        </p>
                      </div>
                    ) : summary ? (
                      <>
                        <div className="summary-document-heading">
                          <span className="summary-document-icon">§</span>
                          <div>
                            <strong>{documentName || "Legal document"}</strong>
                            <span>
                              {activeSummaryId
                                ? `Saved summary #${activeSummaryId}`
                                : "Generated summary"}
                            </span>
                          </div>
                        </div>

                        <div className="summary-content">{summary}</div>

                        <div className="summary-actions">
                          <button
                            type="button"
                            className="button button-secondary"
                            onClick={copySummary}
                          >
                            ▢ Copy summary
                          </button>
                          <button
                            type="button"
                            className="button button-primary"
                            onClick={downloadSummary}
                          >
                            ↓ Download .txt
                          </button>
                        </div>
                      </>
                    ) : (
                      <div className="empty-summary">
                        <div className="empty-illustration">
                          <div className="document-shape">
                            <span />
                            <span />
                            <span />
                            <span />
                          </div>
                          <div className="sparkle sparkle-one">✦</div>
                          <div className="sparkle sparkle-two">✧</div>
                        </div>
                        <h3>Your summary will appear here</h3>
                        <p>
                          Upload a valid PDF or paste legal text on the left,
                          then click Generate summary to review the key points.
                        </p>
                        <div className="empty-features">
                          <span>✓ Concise overview</span>
                          <span>✓ Key legal findings</span>
                          <span>✓ Privacy-preserving history</span>
                        </div>
                      </div>
                    )}
                  </div>
                </section>
              </form>

              <Chatbot
                key={chatSessionKey}
                api={api}
                docToken={docToken}
                documentText={text}
                documentName={documentName || file?.name || "Current document"}
                hasActiveDocument={hasValidDocument}
                isHistoricalSummary={isHistoricalSummary}
              />
            </>
          ) : (
            <section className="history-page">
              <div className="page-heading">
                <div>
                  <p className="eyebrow">YOUR WORKSPACE</p>
                  <h1>Summary history</h1>
                  <p className="page-subtitle">
                    Reopen or delete summaries saved to your account. Original
                    uploaded documents are never stored.
                  </p>
                </div>
                <div className="heading-decoration" aria-hidden="true">
                  ◷
                </div>
              </div>

              {historyLoading ? (
                <div className="panel history-empty">
                  Loading your summaries...
                </div>
              ) : history.length === 0 ? (
                <div className="panel history-empty">
                  <div className="empty-history-icon">◷</div>
                  <h2>No saved summaries yet</h2>
                  <p>Generate your first summary and it will appear here.</p>
                  <button
                    type="button"
                    className="button button-accent"
                    onClick={() => setActiveTab("summarize")}
                  >
                    Go to Summarizer
                  </button>
                </div>
              ) : (
                <div className="history-list">
                  {history.map((item) => (
                    <article className="history-card" key={item.id}>
                      <div className="history-file-icon">§</div>
                      <div className="history-card-content">
                        <h3>{item.document_name || "Untitled document"}</h3>
                        <p>
                          {formatDate(item.created_at)} · Summary #{item.id}
                        </p>
                        <p className="history-preview">
                          {(item.summary_text || "No summary text available.")
                            .slice(0, 180)}
                          {(item.summary_text || "").length > 180 ? "…" : ""}
                        </p>
                      </div>
                      <div className="history-card-actions">
                        <button
                          type="button"
                          className="button button-secondary button-small"
                          onClick={() => openHistoryItem(item)}
                        >
                          Open
                        </button>
                        <button
                          type="button"
                          className="button button-danger button-small"
                          onClick={() => deleteHistoryItem(item)}
                        >
                          Delete
                        </button>
                      </div>
                    </article>
                  ))}
                </div>
              )}
            </section>
          )}

          <footer className="app-footer">
            <span>Legal Document Summarizer</span>
            <span>
              AI-generated summaries and Q&amp;A may omit nuances. Always verify
              important legal details against the original document.
            </span>
          </footer>
        </div>
      </main>
    </div>
  );
}
