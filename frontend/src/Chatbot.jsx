import { useEffect, useRef, useState } from "react";
import "./Chatbot.css";

const SUGGESTED_QUESTIONS = [
  "What was the final decision or order?",
  "What are the main legal issues in this document?",
  "Summarize the key facts briefly.",
];

function getChatbotErrorMessage(requestError) {
  const status = requestError?.response?.status;
  const serverMessage =
    requestError?.response?.data?.error || requestError?.response?.data?.message;

  if (status === 502 || status === 503 || status === 504 || requestError?.code === "ECONNABORTED") {
    return (
      serverMessage ||
      "Gemini is temporarily unavailable or taking too long to respond. Your question has been preserved. Please try again."
    );
  }

  if (serverMessage) {
    return serverMessage;
  }

  if (!requestError?.response) {
    return "Cannot connect to the assistant backend. Your question has been preserved. Please check that Flask is running and try again.";
  }

  return "Gemini is temporarily unavailable. Your question has been preserved. Please try again.";
}

export default function Chatbot({
  api,
  docToken,
  documentText,
  documentName,
  hasActiveDocument,
  isHistoricalSummary,
}) {
  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [failedRequest, setFailedRequest] = useState(null);
  const messagesEndRef = useRef(null);
  const messageIdRef = useRef(0);
  const isSubmittingRef = useRef(false);

  const canChat = Boolean(hasActiveDocument && (docToken || documentText.trim()));

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, loading]);

  async function executeChatRequest(
    targetQuestion,
    historyForRequest,
    baseMessages
  ) {
    if (isSubmittingRef.current) return;
    isSubmittingRef.current = true;
    setError("");
    setFailedRequest(null);
    setLoading(true);

    try {
      const payload = {
        question: targetQuestion,
        history: historyForRequest,
      };

      if (docToken) {
        payload.doc_token = docToken;
      } else if (documentText.trim()) {
        payload.document_text = documentText.trim();
      }

      const response = await api.post("/chat", payload);
      const data = response.data || {};

      setMessages([
        ...baseMessages,
        {
          id: `a-${++messageIdRef.current}`,
          role: "assistant",
          content: data.answer || "The chatbot returned an empty response.",
          sources: data.sources || [],
          model: data.model || "",
        },
      ]);
      setFailedRequest(null);
    } catch (requestError) {
      setError(getChatbotErrorMessage(requestError));
      setFailedRequest({
        question: targetQuestion,
        history: historyForRequest,
        baseMessages,
      });
    } finally {
      isSubmittingRef.current = false;
      setLoading(false);
    }
  }

  async function submitQuestion(rawQuestion) {
    const currentQuestion = rawQuestion.trim();

    if (!canChat) {
      setError("Upload a valid PDF or paste legal text before asking questions.");
      return;
    }

    if (!currentQuestion || loading || isSubmittingRef.current) return;

    const historyForRequest = messages.map((msg) => ({
      role: msg.role,
      content: msg.content,
    }));

    const updatedMessages = [
      ...messages,
      { role: "user", content: currentQuestion, id: `u-${++messageIdRef.current}` },
    ];

    setQuestion("");
    setMessages(updatedMessages);
    await executeChatRequest(currentQuestion, historyForRequest, updatedMessages);
  }

  async function handleRetry() {
    if (!failedRequest || loading || isSubmittingRef.current) return;
    await executeChatRequest(
      failedRequest.question,
      failedRequest.history,
      failedRequest.baseMessages
    );
  }

  function handleFormSubmit(event) {
    event.preventDefault();
    submitQuestion(question);
  }

  function handleNewChat() {
    if (loading || isSubmittingRef.current) return;
    setMessages([]);
    setError("");
    setFailedRequest(null);
    setQuestion("");
  }

  return (
    <section className="legal-chatbot" aria-label="RAG Legal Assistant">
      <div className="chatbot-header">
        <div className="chatbot-title-group">
          <div className="chatbot-eyebrow-row">
            <span className="chatbot-eyebrow">RAG LEGAL ASSISTANT</span>
            <span className={`chatbot-status-badge ${canChat ? "ready" : "idle"}`}>
              {canChat ? "Document Context Active" : "Waiting for Document"}
            </span>
          </div>
          <h2>Ask questions about your legal document</h2>
          <p>
            {canChat
              ? `Using FAISS passage retrieval on "${documentName || "Current document"}" · Temporary session memory only`
              : isHistoricalSummary
                ? "Original document text is not stored for saved summaries. Upload the PDF again to ask questions."
                : "Upload a PDF or paste legal text above to start asking document-grounded questions."}
          </p>
        </div>

        <button
          type="button"
          className="chat-new-button"
          onClick={handleNewChat}
          disabled={loading || (messages.length === 0 && !error)}
          title="Start a fresh chat conversation for the current document"
        >
          New Chat
        </button>
      </div>

      <div className="chatbot-messages" aria-live="polite">
        {!canChat ? (
          <div className="chatbot-empty">
            <strong>No active document context</strong>
            <p>
              {isHistoricalSummary
                ? "For privacy, uploaded documents and full legal texts are never stored in the database. Re-upload or paste the document above to query it with the assistant."
                : "Once you upload a PDF or paste legal text, the assistant indexes it temporarily in your private session so you can ask follow-up questions."}
            </p>
          </div>
        ) : messages.length === 0 ? (
          <div className="chatbot-empty">
            <strong>Document ready for Q&amp;A</strong>
            <p>
              Ask concise or detailed questions, or request follow-ups like
              &ldquo;explain in detail&rdquo; or &ldquo;make it shorter&rdquo;.
            </p>
            <div className="chatbot-suggestions">
              {SUGGESTED_QUESTIONS.map((prompt) => (
                <button
                  key={prompt}
                  type="button"
                  className="chat-suggestion-chip"
                  onClick={() => submitQuestion(prompt)}
                  disabled={loading}
                >
                  {prompt}
                </button>
              ))}
            </div>
          </div>
        ) : (
          messages.map((message, index) => (
            <article
              className={`chat-bubble-row ${message.role}`}
              key={message.id || index}
            >
              <div className={`chat-message ${message.role}`}>
                <div className="chat-message-meta">
                  <span className="chat-message-author">
                    {message.role === "user" ? "You" : "Legal Assistant"}
                  </span>
                </div>
                <p className="chat-message-content">{message.content}</p>
                {message.sources?.length > 0 && (
                  <details className="chat-sources">
                    <summary>
                      View retrieved passages ({message.sources.length})
                    </summary>
                    <div className="chat-sources-list">
                      {message.sources.map((source, sourceIndex) => (
                        <div
                          className="chat-source-passage"
                          key={`${source.passage_id}-${sourceIndex}`}
                        >
                          <div className="chat-source-header">
                            <strong>Passage {source.passage_id}</strong>
                            {typeof source.score === "number" && (
                              <span>Relevance: {(source.score * 100).toFixed(0)}%</span>
                            )}
                          </div>
                          <p>{source.text}</p>
                        </div>
                      ))}
                    </div>
                  </details>
                )}
              </div>
            </article>
          ))
        )}

        {loading && (
          <div className="chat-bubble-row assistant">
            <div className="chat-message assistant chat-typing-bubble">
              <div className="chat-message-meta">
                <span className="chat-message-author">Legal Assistant</span>
              </div>
              <div className="typing-indicator" aria-label="Generating response">
                <span className="typing-dots">
                  <span />
                  <span />
                  <span />
                </span>
                <span>Retrieving passages &amp; waiting for Gemini response...</span>
              </div>
            </div>
          </div>
        )}
        <div ref={messagesEndRef} />
      </div>

      {error && (
        <div className="chatbot-error" role="alert">
          <span className="chatbot-error-text">{error}</span>
          <div className="chatbot-error-actions">
            {failedRequest && (
              <button
                type="button"
                className="chatbot-retry-button"
                onClick={handleRetry}
                disabled={loading}
              >
                Retry
              </button>
            )}
            <button
              type="button"
              className="chatbot-error-dismiss"
              onClick={() => {
                setError("");
                setFailedRequest(null);
              }}
              aria-label="Dismiss chatbot error"
            >
              ×
            </button>
          </div>
        </div>
      )}

      <form className="chatbot-form" onSubmit={handleFormSubmit}>
        <input
          type="text"
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
          placeholder={
            canChat
              ? "Ask a question or follow-up about the current document..."
              : "Upload or paste a document above to ask questions..."
          }
          aria-label="Question about the legal document"
          disabled={!canChat || loading}
        />
        <button
          type="submit"
          className="chat-send-button"
          disabled={!canChat || loading || !question.trim()}
        >
          {loading ? "Sending..." : "Send"}
        </button>
      </form>

      <p className="chatbot-disclaimer">
        Answers are grounded strictly in retrieved passages from your active
        document. Verify critical legal details against the source text.
      </p>
    </section>
  );
}
