const STAGE_STYLES = {
  pending: {
    dot: "bg-slate-300",
    badge: "bg-slate-100 text-slate-600 border-slate-200",
    label: "Pending",
  },
  processing: {
    dot: "bg-indigo-500 animate-pulse",
    badge: "bg-indigo-50 text-indigo-700 border-indigo-200",
    label: "Processing",
  },
  completed: {
    dot: "bg-emerald-500",
    badge: "bg-emerald-50 text-emerald-700 border-emerald-200",
    label: "Completed",
  },
  failed: {
    dot: "bg-rose-500",
    badge: "bg-rose-50 text-rose-700 border-rose-200",
    label: "Failed",
  },
};

function getStageStyle(status) {
  return STAGE_STYLES[(status || "pending").toLowerCase()] || STAGE_STYLES.pending;
}

export default function ProcessingStatus({
  ocrStatus,
  extractionStatus,
  indexingStatus,
  overallStatus,
  compact = false,
}) {
  const stages = [
    { key: "ocr", shortLabel: "OCR", fullLabel: "1. OCR", status: ocrStatus },
    {
      key: "extraction",
      shortLabel: "Extraction",
      fullLabel: "2. Extraction & Storage",
      status: extractionStatus,
    },
    {
      key: "indexing",
      shortLabel: "Indexing",
      fullLabel: "3. Vector Indexing",
      status: indexingStatus,
    },
  ];

  if (compact) {
    return (
      <div className="flex flex-wrap items-center gap-1.5" aria-label={`Processing status: ${overallStatus}`}>
        {stages.map((stage) => {
          const style = getStageStyle(stage.status);
          return (
            <span
              key={stage.key}
              title={`${stage.fullLabel}: ${style.label}`}
              className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 text-xs font-medium ${style.badge}`}
            >
              <span className={`h-1.5 w-1.5 rounded-full ${style.dot}`} aria-hidden="true" />
              <span>{stage.shortLabel}</span>
            </span>
          );
        })}
      </div>
    );
  }

  return (
    <div className="grid gap-2 sm:grid-cols-3">
      {stages.map((stage) => {
        const style = getStageStyle(stage.status);
        return (
          <div
            key={stage.key}
            className="flex items-center justify-between rounded-lg border border-slate-200 bg-white px-3 py-2"
          >
            <span className="text-xs font-medium text-slate-700">{stage.fullLabel}</span>
            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-xs font-medium ${style.badge}`}
            >
              <span className={`h-1.5 w-1.5 rounded-full ${style.dot}`} aria-hidden="true" />
              {style.label}
            </span>
          </div>
        );
      })}
    </div>
  );
}
