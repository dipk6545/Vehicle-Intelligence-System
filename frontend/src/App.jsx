import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

const API_URL = "/ask";

const STARTER_QUESTIONS = [
  "What is the engine oil capacity for Royal Enfield Hunter 350?",
  "What is the brake fluid for Bullet 650?",
  "Show me 5 bikes with mileage greater than 50 kmpl sorted by price ascending",
];

export default function App() {
  const [sessionId] = useState(() => crypto.randomUUID());
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  async function sendMessage(text) {
    const query = (text ?? input).trim();
    if (!query || loading) return;

    setInput("");
    setMessages((prev) => [...prev, { role: "user", text: query }]);
    setLoading(true);

    try {
      const res = await fetch(API_URL, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query, session_id: sessionId }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || data.detail || "Request failed");
      }
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          text: data.answer,
          route: data.route,
          sources: data.sources || [],
        },
      ]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        { role: "assistant", text: err.message, isError: true },
      ]);
    } finally {
      setLoading(false);
    }
  }

  function handleSubmit(e) {
    e.preventDefault();
    sendMessage();
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", width: "100%", height: "100vh", background: "#f5f7fa", fontFamily: "system-ui, sans-serif" }}>
      {/* Header */}
      <header style={{ background: "#fff", borderBottom: "1px solid #e5e7eb", padding: "0.85rem 1.25rem", textAlign: "center" }}>
        <div style={{ fontWeight: 700, fontSize: "1.1rem", color: "#111827" }}>Vehicle Intelligence System</div>
        <div style={{ fontSize: "0.8rem", color: "#6b7280" }}>Ask about vehicle specs, prices, or Royal Enfield manuals</div>
      </header>

      {/* Chat Messages */}
      <main style={{ flex: 1, overflowY: "auto", padding: "1.25rem 1rem" }}>
        <div style={{ maxWidth: 1100, width: "100%", margin: "0 auto", display: "flex", flexDirection: "column", gap: "1rem" }}>
          {messages.length === 0 && (
            <div style={{ textAlign: "center", marginTop: "3rem", color: "#6b7280" }}>
              <p style={{ marginBottom: "1rem" }}>Try asking a question:</p>
              <div style={{ display: "flex", flexDirection: "column", gap: "0.5rem", alignItems: "center" }}>
                {STARTER_QUESTIONS.map((q, i) => (
                  <button
                    key={i}
                    onClick={() => sendMessage(q)}
                    style={{
                      background: "#fff",
                      border: "1px solid #d1d5db",
                      borderRadius: 8,
                      padding: "0.55rem 0.9rem",
                      fontSize: "0.88rem",
                      color: "#374151",
                      cursor: "pointer",
                      maxWidth: 520,
                    }}
                  >
                    {q}
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages.map((msg, idx) => {
            const isUser = msg.role === "user";
            return (
              <div
                key={idx}
                style={{
                  display: "flex",
                  justifyContent: isUser ? "flex-end" : "flex-start",
                }}
              >
                <div
                  style={{
                    maxWidth: "80%",
                    padding: "0.85rem 1rem",
                    borderRadius: 12,
                    background: isUser ? "#2563eb" : msg.isError ? "#fee2e2" : "#fff",
                    color: isUser ? "#fff" : msg.isError ? "#b91c1c" : "#1f2937",
                    border: isUser ? "none" : "1px solid #e5e7eb",
                    boxShadow: "0 1px 2px rgba(0,0,0,0.04)",
                  }}
                >
                  {msg.route && (
                    <span
                      style={{
                        display: "inline-block",
                        fontSize: "0.7rem",
                        fontWeight: 600,
                        textTransform: "uppercase",
                        padding: "0.15rem 0.5rem",
                        borderRadius: 999,
                        background: "#dbeafe",
                        color: "#1d4ed8",
                        marginBottom: "0.5rem",
                      }}
                    >
                      {msg.route}
                    </span>
                  )}

                  <div className="markdown-body" style={{ lineHeight: 1.5, fontSize: "0.95rem", overflowX: "auto" }}>
                    {isUser ? msg.text : <ReactMarkdown remarkPlugins={[remarkGfm]}>{msg.text}</ReactMarkdown>}
                  </div>

                  {msg.sources && msg.sources.length > 0 && (
                    <div style={{ borderTop: "1px solid #e5e7eb", marginTop: "0.75rem", paddingTop: "0.5rem", fontSize: "0.78rem", color: "#4b5563" }}>
                      <strong>Sources:</strong>
                      {msg.sources.map((src, sIdx) => (
                        <div key={sIdx} style={{ marginTop: "0.3rem", background: "#f9fafb", padding: "0.35rem 0.5rem", borderRadius: 6, overflowX: "auto" }}>
                          {src.manual_name
                            ? `${src.manual_name} | ${src.section || ""} | Pages: ${src.pages?.length ? src.pages.join(", ") : "N/A"}`
                            : src.sql
                            ? `SQL: ${src.sql}`
                            : JSON.stringify(src)}
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            );
          })}

          {loading && (
            <div style={{ display: "flex", justifyContent: "flex-start" }}>
              <div style={{ background: "#fff", border: "1px solid #e5e7eb", borderRadius: 12, padding: "0.75rem 1rem", color: "#6b7280", fontSize: "0.9rem" }}>
                Thinking...
              </div>
            </div>
          )}

          <div ref={bottomRef} />
        </div>
      </main>

      {/* Bottom Input Bar */}
      <footer style={{ background: "#fff", borderTop: "1px solid #e5e7eb", padding: "0.85rem 1rem" }}>
        <form onSubmit={handleSubmit} style={{ maxWidth: 1100, width: "100%", margin: "0 auto", display: "flex", gap: "0.5rem" }}>
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Message Vehicle Intelligence System..."
            style={{
              flex: 1,
              padding: "0.75rem 1rem",
              fontSize: "0.95rem",
              border: "1px solid #d1d5db",
              borderRadius: 10,
              outline: "none",
            }}
          />
          <button
            type="submit"
            disabled={loading || !input.trim()}
            style={{
              padding: "0.75rem 1.25rem",
              fontSize: "0.95rem",
              fontWeight: 600,
              background: loading || !input.trim() ? "#93c5fd" : "#2563eb",
              color: "#fff",
              border: "none",
              borderRadius: 10,
              cursor: loading || !input.trim() ? "not-allowed" : "pointer",
            }}
          >
            Send
          </button>
        </form>
      </footer>
    </div>
  );
}
