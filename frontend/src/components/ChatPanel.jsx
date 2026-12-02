import { useEffect, useRef, useState } from "react";
import { askInvoices } from "../services/api";

const SUGGESTED_QUESTIONS = [
  "How many invoices are uploaded?",
  "What is the total invoice amount?",
  "Which invoices require approval?",
];

export default function ChatPanel({ indexedCount, totalCount, onCitationSelect }) {
  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState([]);
  const [isAsking, setIsAsking] = useState(false);
  const [inputError, setInputError] = useState("");
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isAsking]);

  async function submitQuestion(rawText) {
    const trimmed = rawText.trim();
    if (!trimmed) {
      setInputError("Please enter a question about your uploaded invoices.");
      return;
    }
    if (trimmed.length > 1000) {
      setInputError("Question must be 1,000 characters or fewer.");
      return;
    }
    if (isAsking) return;

    setInputError("");
    setQuestion("");

    const userMsg = {
      id: `user-${Date.now()}`,
      role: "user",
      content: trimmed,
    };
    setMessages((prev) => [...prev, userMsg]);
    setIsAsking(true);

    try {
      const data = await askInvoices(trimmed);
      const validSources = Array.isArray(data?.sources)
        ? data.sources.filter(
            (src) => src && typeof src.file_name === "string" && src.file_name.trim()
          )
        : [];

      const assistantMsg = {
        id: `assistant-${Date.now()}`,
        role: "assistant",
        content: data?.answer || "I couldn't find this information in the uploaded invoices.",
        found: Boolean(data?.found),
        sources: validSources,
        errorCode: data?.error_code || null,
        isError: Boolean(data?.error_code),
      };
      setMessages((prev) => [...prev, assistantMsg]);
    } catch (error) {
      setMessages((prev) => [
        ...prev,
        {
          id: `error-${Date.now()}`,
          role: "assistant",
          content: error.message || "Failed to reach the invoice Q&A service.",
          found: false,
          sources: [],
          isError: true,
        },
      ]);
    } finally {
      setIsAsking(false);
    }
  }

  function handleFormSubmit(event) {
    event.preventDefault();
    submitQuestion(question);
  }

  return (
    <section
      aria-labelledby="chat-panel-heading"
      className="flex h-full min-h-[520px] flex-col rounded-xl border border-slate-200 bg-white shadow-xs xl:max-h-[calc(100vh-7rem)]"
    >
      {/* Header */}
      <div className="border-b border-slate-200 px-5 py-4">
        <div className="flex items-center justify-between gap-2">
          <h2 id="chat-panel-heading" className="text-sm font-semibold text-slate-900">
            Invoice Q&amp;A
          </h2>
          <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-[11px] font-medium text-slate-600 tabular-nums">
            {indexedCount} indexed
          </span>
        </div>
        <p className="mt-0.5 text-xs text-slate-500">
          Ask grounded questions about uploaded invoices with source citations
        </p>
      </div>

      {/* Messages area */}
      <div className="flex-1 space-y-4 overflow-y-auto px-4 py-4">
        {messages.length === 0 ? (
          <div className="flex h-full flex-col justify-center py-6 text-center">
            <p className="text-sm font-medium text-slate-700">
              {totalCount === 0
                ? "Upload an invoice to get started"
                : indexedCount === 0
                  ? "Waiting for invoice indexing to complete"
                  : "Ask a question about your invoices"}
            </p>
            <p className="mx-auto mt-1 max-w-xs text-xs leading-relaxed text-slate-500">
              Answers are strictly grounded in uploaded invoice text and exact database records.
            </p>

            <div className="mt-5 flex flex-col gap-2">
              {SUGGESTED_QUESTIONS.map((suggestion) => (
                <button
                  key={suggestion}
                  type="button"
                  disabled={isAsking}
                  onClick={() => submitQuestion(suggestion)}
                  className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-left text-xs font-medium text-slate-700 transition-colors hover:border-slate-300 hover:bg-slate-100 disabled:opacity-50"
                >
                  {suggestion}
                </button>
              ))}
            </div>
          </div>
        ) : (
          messages.map((msg) => {
            if (msg.role === "user") {
              return (
                <div key={msg.id} className="flex justify-end">
                  <div className="max-w-[85%] rounded-2xl rounded-br-sm bg-slate-900 px-3.5 py-2.5 text-xs leading-relaxed text-white">
                    {msg.content}
                  </div>
                </div>
              );
            }

            return (
              <div key={msg.id} className="flex justify-start">
                <div
                  className={`w-full rounded-2xl rounded-bl-sm border px-3.5 py-3 text-xs leading-relaxed ${
                    msg.isError
                      ? "border-rose-200 bg-rose-50 text-rose-800"
                      : !msg.found
                        ? "border-amber-200 bg-amber-50/70 text-amber-900"
                        : "border-slate-200 bg-slate-50 text-slate-800"
                  }`}
                >
                  <p className="whitespace-pre-line">{msg.content}</p>

                  {/* Strictly grounded source citations */}
                  {msg.sources && msg.sources.length > 0 && (
                    <div className="mt-3 border-t border-slate-200/80 pt-2.5">
                      <p className="text-[10px] font-semibold uppercase tracking-wider text-slate-500">
                        Sources
                      </p>
                      <div className="mt-1.5 flex flex-wrap gap-1.5">
                        {msg.sources.map((src, idx) => (
                          <button
                            key={`${src.invoice_id}-${src.file_name}-${src.page_number ?? "db"}-${idx}`}
                            type="button"
                            onClick={() => onCitationSelect && onCitationSelect(src.invoice_id)}
                            className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-white px-2 py-1 text-[11px] font-medium text-slate-700 transition-colors hover:border-indigo-300 hover:text-indigo-700"
                            title={`Inspect invoice #${src.invoice_id}`}
                          >
                            <span className="max-w-[160px] truncate font-mono">
                              {src.file_name}
                            </span>
                            {src.page_number !== null && src.page_number !== undefined && (
                              <span className="text-slate-400">· p.{src.page_number}</span>
                            )}
                            <span className="text-slate-400">· #{src.invoice_id}</span>
                          </button>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              </div>
            );
          })
        )}

        {isAsking && (
          <div className="flex justify-start">
            <div className="inline-flex items-center gap-2 rounded-2xl rounded-bl-sm border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-xs text-slate-600">
              <span
                className="h-3.5 w-3.5 animate-spin rounded-full border-2 border-indigo-600 border-t-transparent"
                aria-hidden="true"
              />
              Searching uploaded invoices...
            </div>
          </div>
        )}

        <div ref={bottomRef} />
      </div>

      {/* Input form */}
      <form onSubmit={handleFormSubmit} className="border-t border-slate-200 p-3.5">
        {inputError && (
          <p role="alert" className="mb-2 text-xs text-rose-700">
            {inputError}
          </p>
        )}
        <div className="flex items-center gap-2">
          <label htmlFor="invoice-question-input" className="sr-only">
            Ask a question about uploaded invoices
          </label>
          <input
            id="invoice-question-input"
            type="text"
            value={question}
            onChange={(e) => {
              setQuestion(e.target.value);
              if (inputError) setInputError("");
            }}
            disabled={isAsking}
            maxLength={1000}
            placeholder="Ask about vendors, totals, payment terms..."
            className="min-w-0 flex-1 rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/20 disabled:bg-slate-50"
          />
          <button
            type="submit"
            disabled={isAsking}
            className="shrink-0 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white transition-colors hover:bg-indigo-700 focus:outline-none focus:ring-2 focus:ring-indigo-500 focus:ring-offset-2 disabled:cursor-not-allowed disabled:bg-indigo-400"
          >
            {isAsking ? "Asking..." : "Ask"}
          </button>
        </div>
      </form>
    </section>
  );
}
