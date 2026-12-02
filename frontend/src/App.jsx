import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import ChatPanel from "./components/ChatPanel";
import InvoiceTable from "./components/InvoiceTable";
import UploadBox from "./components/UploadBox";
import { fetchInvoices } from "./services/api";

const POLL_INTERVAL_MS = 1800;

export default function App() {
  const [invoices, setInvoices] = useState([]);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState("");
  const [selectedInvoiceId, setSelectedInvoiceId] = useState(null);
  const inFlightRef = useRef(false);
  const pendingRefreshRef = useRef(false);

  const loadInvoices = useCallback(async ({ silent = false } = {}) => {
    if (inFlightRef.current) {
      pendingRefreshRef.current = true;
      return;
    }
    inFlightRef.current = true;
    if (!silent) {
      setLoading(true);
    }

    try {
      const data = await fetchInvoices();
      setInvoices(Array.isArray(data) ? data : []);
      setLoadError("");
    } catch (error) {
      setLoadError(
        error.message || "Unable to load invoices from the backend."
      );
    } finally {
      inFlightRef.current = false;
      if (!silent) {
        setLoading(false);
      }
      if (pendingRefreshRef.current) {
        pendingRefreshRef.current = false;
        loadInvoices({ silent: true });
      }
    }
  }, []);

  // Initial fetch on page load
  useEffect(() => {
    loadInvoices();
  }, [loadInvoices]);

  // Determine whether any invoice is actively processing
  const hasActiveProcessing = useMemo(
    () => invoices.some((inv) => inv.overall_status === "processing"),
    [invoices]
  );

  // Poll every ~1.8s only while at least one invoice is still processing
  useEffect(() => {
    if (!hasActiveProcessing) return undefined;

    const timerId = window.setInterval(() => {
      loadInvoices({ silent: true });
    }, POLL_INTERVAL_MS);

    return () => {
      window.clearInterval(timerId);
    };
  }, [hasActiveProcessing, loadInvoices]);

  const indexedCount = useMemo(
    () => invoices.filter((inv) => inv.indexing_status === "completed").length,
    [invoices]
  );

  const handleUploadSuccess = useCallback(
    (uploadResponse) => {
      if (uploadResponse?.invoice_id) {
        setSelectedInvoiceId(uploadResponse.invoice_id);
      }
      // Immediately refresh so the newly created record appears and starts polling
      loadInvoices({ silent: true });
    },
    [loadInvoices]
  );

  const handleCitationSelect = useCallback((invoiceId) => {
    setSelectedInvoiceId(invoiceId);
  }, []);

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      {/* Compact Application Header */}
      <header className="sticky top-0 z-20 border-b border-slate-200 bg-white/95 backdrop-blur-xs">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3.5 sm:px-6 lg:px-8">
          <div className="flex items-center gap-3">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-600 text-white shadow-xs">
              <svg
                className="h-4 w-4"
                fill="none"
                viewBox="0 0 24 24"
                strokeWidth="2"
                stroke="currentColor"
                aria-hidden="true"
              >
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  d="M19.5 14.25v-2.625a3.375 3.375 0 0 0-3.375-3.375h-1.5A1.125 1.125 0 0 1 13.5 7.125v-1.5a3.375 3.375 0 0 0-3.375-3.375H8.25m0 12.75h7.5m-7.5 3H12M10.5 2.25H5.625c-.621 0-1.125.504-1.125 1.125v17.25c0 .621.504 1.125 1.125 1.125h12.75c.621 0 1.125-.504 1.125-1.125V11.25a9 9 0 0 0-9-9Z"
                />
              </svg>
            </div>
            <div>
              <h1 className="text-base font-semibold tracking-tight text-slate-900">
                Invoice Intelligence Assistant
              </h1>
              <p className="text-xs text-slate-500">
                OCR, Structured Extraction, Approval Automation &amp; Grounded RAG
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            {hasActiveProcessing && (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-indigo-200 bg-indigo-50 px-2.5 py-1 text-xs font-medium text-indigo-700">
                <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-indigo-600" />
                Processing active
              </span>
            )}
            <button
              type="button"
              onClick={() => loadInvoices()}
              disabled={loading}
              className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-50 disabled:opacity-50"
            >
              {loading ? "Refreshing..." : "Refresh"}
            </button>
          </div>
        </div>
      </header>

      {/* Main Single-Page Workspace */}
      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6 lg:px-8">
        <div className="grid gap-6 xl:grid-cols-12 xl:items-start">
          {/* Left Primary Column: Upload + Invoice Table */}
          <div className="space-y-6 xl:col-span-8">
            <UploadBox onUploadSuccess={handleUploadSuccess} />
            <InvoiceTable
              invoices={invoices}
              loading={loading}
              error={loadError}
              selectedInvoiceId={selectedInvoiceId}
              onSelectInvoice={setSelectedInvoiceId}
              onRetryLoad={() => loadInvoices()}
            />
          </div>

          {/* Right Column: Sticky Grounded Q&A Chat */}
          <aside className="xl:sticky xl:top-20 xl:col-span-4">
            <ChatPanel
              indexedCount={indexedCount}
              totalCount={invoices.length}
              onCitationSelect={handleCitationSelect}
            />
          </aside>
        </div>
      </main>
    </div>
  );
}
