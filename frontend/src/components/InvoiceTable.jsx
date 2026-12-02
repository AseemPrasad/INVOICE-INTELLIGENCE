import { Fragment, useState } from "react";
import ProcessingStatus from "./ProcessingStatus";

const APPROVAL_BADGES = {
  needs_approval: {
    label: "Needs Approval",
    classes: "border-rose-200 bg-rose-50 text-rose-700",
  },
  no_approval_required: {
    label: "No Approval Required",
    classes: "border-emerald-200 bg-emerald-50 text-emerald-700",
  },
  needs_review: {
    label: "Needs Review",
    classes: "border-amber-200 bg-amber-50 text-amber-800",
  },
  pending: {
    label: "Pending",
    classes: "border-slate-200 bg-slate-100 text-slate-600",
  },
};

const OVERALL_LABELS = {
  processing: {
    label: "Processing",
    classes: "text-indigo-700",
  },
  completed: {
    label: "Completed",
    classes: "text-emerald-700",
  },
  needs_review: {
    label: "Needs Review",
    classes: "text-amber-700",
  },
  failed: {
    label: "Failed",
    classes: "text-rose-700",
  },
};

/** Format decimal monetary strings without floating-point rounding. */
function formatExactDecimal(value) {
  if (value === null || value === undefined || value === "") {
    return null;
  }
  const str = String(value).trim();
  const match = str.match(/^(-?)(\d+)(?:\.(\d+))?$/);
  if (!match) {
    return str;
  }
  const [, sign, intPart, fracPart = ""] = match;
  const withCommas = intPart.replace(/\B(?=(\d{3})+(?!\d))/g, ",");
  const paddedFrac = (fracPart + "00").slice(0, Math.max(2, fracPart.length));
  return `${sign}${withCommas}.${paddedFrac}`;
}

function formatTimestamp(isoString) {
  if (!isoString) return "—";
  const parsed = new Date(isoString);
  if (Number.isNaN(parsed.getTime())) return isoString;
  return parsed.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function formatFieldLabel(fieldName) {
  return fieldName.replace(/_/g, " ");
}

export default function InvoiceTable({
  invoices,
  loading,
  error,
  selectedInvoiceId,
  onSelectInvoice,
  onRetryLoad,
}) {
  const [copiedId, setCopiedId] = useState(null);

  async function handleCopyDraft(invoiceId, draftText) {
    if (!draftText) return;
    try {
      await navigator.clipboard.writeText(draftText);
      setCopiedId(invoiceId);
      setTimeout(() => {
        setCopiedId((current) => (current === invoiceId ? null : current));
      }, 2000);
    } catch {
      // Clipboard API may be unavailable in restricted contexts
    }
  }

  return (
    <section
      aria-labelledby="invoices-table-heading"
      className="rounded-xl border border-slate-200 bg-white shadow-xs"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-5 py-4">
        <div>
          <h2 id="invoices-table-heading" className="text-sm font-semibold text-slate-900">
            Uploaded Invoices
          </h2>
          <p className="mt-0.5 text-xs text-slate-500">
            Click any row to inspect extracted fields, stage statuses, and finance email drafts
          </p>
        </div>
        <span className="rounded-full bg-slate-100 px-2.5 py-1 text-xs font-medium text-slate-700 tabular-nums">
          {invoices.length} {invoices.length === 1 ? "invoice" : "invoices"}
        </span>
      </div>

      {error && (
        <div
          role="alert"
          className="m-4 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-800"
        >
          <span>{error}</span>
          {onRetryLoad && (
            <button
              type="button"
              onClick={onRetryLoad}
              className="rounded-md border border-rose-300 bg-white px-2.5 py-1 font-medium text-rose-700 hover:bg-rose-50"
            >
              Retry
            </button>
          )}
        </div>
      )}

      {loading && invoices.length === 0 ? (
        <div className="flex items-center justify-center gap-2.5 px-6 py-12 text-sm text-slate-500">
          <span
            className="h-4 w-4 animate-spin rounded-full border-2 border-slate-400 border-t-transparent"
            aria-hidden="true"
          />
          Loading invoices...
        </div>
      ) : invoices.length === 0 ? (
        <div className="px-6 py-12 text-center">
          <p className="text-sm font-medium text-slate-700">No invoices uploaded yet</p>
          <p className="mt-1 text-xs text-slate-500">
            Upload a PDF or scanned invoice image above to extract fields, evaluate approval rules, and enable Q&amp;A.
          </p>
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="min-w-full divide-y divide-slate-200 text-left text-sm">
            <thead className="bg-slate-50/80 text-xs font-semibold uppercase tracking-wide text-slate-500">
              <tr>
                <th scope="col" className="px-4 py-3">
                  File &amp; Vendor
                </th>
                <th scope="col" className="px-4 py-3">
                  Invoice # / Date
                </th>
                <th scope="col" className="px-4 py-3 text-right">
                  Total
                </th>
                <th scope="col" className="px-4 py-3">
                  Processing Pipeline
                </th>
                <th scope="col" className="px-4 py-3">
                  Approval
                </th>
                <th scope="col" className="px-4 py-3 text-right">
                  Details
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 bg-white">
              {invoices.map((invoice) => {
                const isExpanded = selectedInvoiceId === invoice.id;
                const approvalBadge =
                  APPROVAL_BADGES[invoice.approval_status] || APPROVAL_BADGES.pending;
                const overallMeta =
                  OVERALL_LABELS[invoice.overall_status] || OVERALL_LABELS.processing;
                const formattedAmount = formatExactDecimal(invoice.total_amount);
                const hasMissingFields =
                  Array.isArray(invoice.missing_fields) && invoice.missing_fields.length > 0;
                const isDoneExtracting = invoice.extraction_status === "completed";

                return (
                  <Fragment key={invoice.id}>
                    <tr
                      onClick={() => onSelectInvoice(isExpanded ? null : invoice.id)}
                      className={`cursor-pointer transition-colors ${
                        isExpanded ? "bg-indigo-50/40" : "hover:bg-slate-50/80"
                      }`}
                    >
                      {/* File & Vendor */}
                      <td className="px-4 py-3.5 align-top">
                        <div className="font-medium text-slate-900">
                          {invoice.vendor_name || (
                            <span
                              className={
                                invoice.ocr_status === "failed" ||
                                invoice.extraction_status === "failed"
                                  ? "text-rose-600"
                                  : "text-slate-400"
                              }
                            >
                              {invoice.ocr_status === "failed"
                                ? "OCR failed"
                                : invoice.extraction_status === "failed"
                                  ? "Extraction failed"
                                  : isDoneExtracting
                                    ? "Missing vendor"
                                    : "Pending extraction"}
                            </span>
                          )}
                        </div>
                        <div className="mt-0.5 flex flex-wrap items-center gap-1.5 text-xs text-slate-500">
                          <span className="max-w-[200px] truncate font-mono" title={invoice.file_name}>
                            {invoice.file_name}
                          </span>
                          <span aria-hidden="true">·</span>
                          <span className="tabular-nums">#{invoice.id}</span>
                        </div>
                        {hasMissingFields && (
                          <div className="mt-1.5 flex flex-wrap gap-1">
                            {invoice.missing_fields.map((field) => (
                              <span
                                key={field}
                                className="rounded bg-amber-50 px-1.5 py-0.5 text-[11px] font-medium text-amber-800 ring-1 ring-amber-200"
                              >
                                Missing {formatFieldLabel(field)}
                              </span>
                            ))}
                          </div>
                        )}
                        {invoice.error_message && (
                          <p
                            className="mt-1.5 max-w-xs text-xs text-rose-700"
                            title={invoice.error_message}
                          >
                            Error: {invoice.error_message}
                          </p>
                        )}
                      </td>

                      {/* Invoice # / Date */}
                      <td className="px-4 py-3.5 align-top text-xs">
                        <div className="font-mono font-medium text-slate-800">
                          {invoice.invoice_number || <span className="text-slate-400">—</span>}
                        </div>
                        <div className="mt-1 text-slate-500 tabular-nums">
                          {invoice.invoice_date || <span className="text-slate-400">—</span>}
                        </div>
                      </td>

                      {/* Total & Currency */}
                      <td className="px-4 py-3.5 text-right align-top whitespace-nowrap">
                        {formattedAmount !== null ? (
                          <div className="font-semibold text-slate-900 tabular-nums">
                            {invoice.currency ? `${invoice.currency} ` : ""}
                            {formattedAmount}
                          </div>
                        ) : (
                          <span className="text-xs text-slate-400">—</span>
                        )}
                        <div className="mt-0.5 text-[11px] text-slate-500">
                          {invoice.currency || (isDoneExtracting ? "No currency" : "")}
                        </div>
                      </td>

                      {/* 3-Stage Processing Pipeline */}
                      <td className="px-4 py-3.5 align-top">
                        <ProcessingStatus
                          ocrStatus={invoice.ocr_status}
                          extractionStatus={invoice.extraction_status}
                          indexingStatus={invoice.indexing_status}
                          overallStatus={invoice.overall_status}
                          compact
                        />
                        <div className={`mt-1 text-[11px] font-medium ${overallMeta.classes}`}>
                          Workflow: {overallMeta.label}
                        </div>
                      </td>

                      {/* Separate Approval Status */}
                      <td className="px-4 py-3.5 align-top whitespace-nowrap">
                        <span
                          className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-medium ${approvalBadge.classes}`}
                        >
                          {approvalBadge.label}
                        </span>
                        {invoice.email_draft && (
                          <div className="mt-1 text-[11px] font-medium text-indigo-600">
                            Email draft ready
                          </div>
                        )}
                      </td>

                      {/* Expand Toggle */}
                      <td className="px-4 py-3.5 text-right align-top whitespace-nowrap">
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            onSelectInvoice(isExpanded ? null : invoice.id);
                          }}
                          aria-expanded={isExpanded}
                          className="rounded-md border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
                        >
                          {isExpanded ? "Hide" : "Inspect"}
                        </button>
                      </td>
                    </tr>

                    {isExpanded && (
                      <tr className="bg-slate-50/70">
                        <td colSpan={6} className="px-5 py-4">
                          <div className="space-y-4">
                            {/* Stage breakdown */}
                            <div>
                              <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                                Processing Stages
                              </h3>
                              <div className="mt-2">
                                <ProcessingStatus
                                  ocrStatus={invoice.ocr_status}
                                  extractionStatus={invoice.extraction_status}
                                  indexingStatus={invoice.indexing_status}
                                  overallStatus={invoice.overall_status}
                                />
                              </div>
                            </div>

                            {/* Failure banner if present */}
                            {invoice.error_message && (
                              <div className="rounded-lg border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs text-rose-800">
                                <span className="font-semibold">Processing Error: </span>
                                {invoice.error_message}
                              </div>
                            )}

                            {/* Extracted Fields Grid */}
                            <div>
                              <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                                Extracted Fields &amp; Metadata
                              </h3>
                              <dl className="mt-2 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                                <div className="rounded-lg border border-slate-200 bg-white px-3 py-2">
                                  <dt className="text-[11px] font-medium text-slate-500">Vendor</dt>
                                  <dd className="mt-0.5 text-xs font-semibold text-slate-900">
                                    {invoice.vendor_name || "Not extracted"}
                                  </dd>
                                </div>
                                <div className="rounded-lg border border-slate-200 bg-white px-3 py-2">
                                  <dt className="text-[11px] font-medium text-slate-500">
                                    Invoice Number
                                  </dt>
                                  <dd className="mt-0.5 font-mono text-xs font-semibold text-slate-900">
                                    {invoice.invoice_number || "Not extracted"}
                                  </dd>
                                </div>
                                <div className="rounded-lg border border-slate-200 bg-white px-3 py-2">
                                  <dt className="text-[11px] font-medium text-slate-500">
                                    Invoice Date
                                  </dt>
                                  <dd className="mt-0.5 text-xs font-semibold text-slate-900 tabular-nums">
                                    {invoice.invoice_date || "Not extracted"}
                                  </dd>
                                </div>
                                <div className="rounded-lg border border-slate-200 bg-white px-3 py-2">
                                  <dt className="text-[11px] font-medium text-slate-500">
                                    Total &amp; Currency
                                  </dt>
                                  <dd className="mt-0.5 text-xs font-semibold text-slate-900 tabular-nums">
                                    {formattedAmount !== null
                                      ? `${invoice.currency ? `${invoice.currency} ` : ""}${formattedAmount}`
                                      : "Not extracted"}
                                  </dd>
                                </div>
                              </dl>
                              <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-slate-500">
                                <span>Uploaded: {formatTimestamp(invoice.created_at)}</span>
                                <span>
                                  Review Required:{" "}
                                  <strong className="text-slate-700">
                                    {invoice.review_required ? "Yes" : "No"}
                                  </strong>
                                </span>
                                {hasMissingFields && (
                                  <span>
                                    Missing Fields:{" "}
                                    <strong className="text-amber-800">
                                      {invoice.missing_fields.join(", ")}
                                    </strong>
                                  </span>
                                )}
                              </div>
                            </div>

                            {/* Finance Email Draft */}
                            {invoice.email_draft && (
                              <div className="rounded-lg border border-indigo-200 bg-white p-4">
                                <div className="flex flex-wrap items-center justify-between gap-2">
                                  <div className="flex items-center gap-2">
                                    <h3 className="text-xs font-semibold uppercase tracking-wide text-indigo-700">
                                      Finance Approval Email Draft
                                    </h3>
                                    <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[11px] font-medium text-slate-600">
                                      Draft only · Not sent
                                    </span>
                                  </div>
                                  <button
                                    type="button"
                                    onClick={() => handleCopyDraft(invoice.id, invoice.email_draft)}
                                    className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-100"
                                  >
                                    {copiedId === invoice.id ? "Copied" : "Copy Draft"}
                                  </button>
                                </div>
                                <pre className="mt-2.5 overflow-x-auto whitespace-pre-wrap rounded-md bg-slate-50 p-3 font-sans text-xs leading-relaxed text-slate-800">
                                  {invoice.email_draft}
                                </pre>
                              </div>
                            )}
                          </div>
                        </td>
                      </tr>
                    )}
                  </Fragment>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
