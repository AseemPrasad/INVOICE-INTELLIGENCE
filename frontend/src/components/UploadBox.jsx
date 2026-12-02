import { useRef, useState } from "react";
import { uploadInvoice } from "../services/api";

const ACCEPTED_EXTENSIONS = [".pdf", ".png", ".jpg", ".jpeg"];
const MAX_SIZE_MB = 10;
const MAX_SIZE_BYTES = MAX_SIZE_MB * 1024 * 1024;

function validateClientFile(file) {
  if (!file) {
    return "Please select an invoice file to upload.";
  }
  const lowerName = file.name.toLowerCase();
  const hasValidExt = ACCEPTED_EXTENSIONS.some((ext) => lowerName.endsWith(ext));
  if (!hasValidExt) {
    return "Unsupported file format. Please upload a PDF, PNG, JPG, or JPEG invoice.";
  }
  if (file.size === 0) {
    return "The selected file is empty (0 bytes).";
  }
  if (file.size > MAX_SIZE_BYTES) {
    const sizeMb = (file.size / (1024 * 1024)).toFixed(2);
    return `File size (${sizeMb} MB) exceeds the ${MAX_SIZE_MB} MB limit.`;
  }
  return null;
}

export default function UploadBox({ onUploadSuccess }) {
  const inputRef = useRef(null);
  const [isDragging, setIsDragging] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [selectedName, setSelectedName] = useState("");
  const [feedback, setFeedback] = useState(null); // { type: "success" | "error", message: string }

  async function handleFile(file) {
    if (!file || isUploading) return;

    const clientError = validateClientFile(file);
    if (clientError) {
      setFeedback({ type: "error", message: clientError });
      return;
    }

    setIsUploading(true);
    setSelectedName(file.name);
    setFeedback(null);

    try {
      const result = await uploadInvoice(file);
      setFeedback({
        type: "success",
        message: `"${result.file_name}" accepted (#${result.invoice_id}). Processing OCR, extraction, and vector indexing in the background.`,
      });
      if (onUploadSuccess) {
        onUploadSuccess(result);
      }
    } catch (error) {
      setFeedback({
        type: "error",
        message: error.message || "Failed to upload invoice. Please try again.",
      });
    } finally {
      setIsUploading(false);
      setSelectedName("");
      if (inputRef.current) {
        inputRef.current.value = "";
      }
    }
  }

  function handleDragOver(event) {
    event.preventDefault();
    if (!isUploading) {
      setIsDragging(true);
    }
  }

  function handleDragLeave(event) {
    event.preventDefault();
    setIsDragging(false);
  }

  function handleDrop(event) {
    event.preventDefault();
    setIsDragging(false);
    const droppedFile = event.dataTransfer?.files?.[0];
    if (droppedFile) {
      handleFile(droppedFile);
    }
  }

  function handleInputChange(event) {
    const pickedFile = event.target.files?.[0];
    if (pickedFile) {
      handleFile(pickedFile);
    }
  }

  return (
    <section
      aria-labelledby="upload-section-heading"
      className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 id="upload-section-heading" className="text-sm font-semibold text-slate-900">
            Upload Invoice
          </h2>
          <p className="mt-0.5 text-xs text-slate-500">
            PDF, PNG, JPG, or JPEG · Max {MAX_SIZE_MB} MB · Up to 10 PDF pages
          </p>
        </div>
        <div className="flex items-center gap-1.5 text-[11px] font-medium text-slate-500">
          {["PDF", "PNG", "JPG", "JPEG"].map((fmt) => (
            <span
              key={fmt}
              className="rounded border border-slate-200 bg-slate-50 px-1.5 py-0.5 font-mono text-slate-600"
            >
              {fmt}
            </span>
          ))}
        </div>
      </div>

      <div
        role="button"
        tabIndex={isUploading ? -1 : 0}
        aria-disabled={isUploading}
        aria-label="Upload invoice file by clicking or dragging and dropping"
        onClick={() => !isUploading && inputRef.current?.click()}
        onKeyDown={(e) => {
          if (!isUploading && (e.key === "Enter" || e.key === " ")) {
            e.preventDefault();
            inputRef.current?.click();
          }
        }}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        className={`mt-4 flex flex-col items-center justify-center rounded-lg border-2 border-dashed px-6 py-7 text-center transition-colors focus:outline-none focus:ring-2 focus:ring-indigo-500 focus:ring-offset-2 ${
          isUploading
            ? "cursor-wait border-indigo-200 bg-indigo-50/40"
            : isDragging
              ? "cursor-copy border-indigo-500 bg-indigo-50/60"
              : "cursor-pointer border-slate-300 bg-slate-50/50 hover:border-slate-400 hover:bg-slate-50"
        }`}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".pdf,.png,.jpg,.jpeg,application/pdf,image/png,image/jpeg"
          onChange={handleInputChange}
          disabled={isUploading}
          className="hidden"
          aria-hidden="true"
        />

        {isUploading ? (
          <div className="flex flex-col items-center gap-2">
            <span
              className="h-6 w-6 animate-spin rounded-full border-2 border-indigo-600 border-t-transparent"
              aria-hidden="true"
            />
            <p className="text-sm font-medium text-indigo-700">
              Uploading <span className="font-semibold">{selectedName}</span>...
            </p>
            <p className="text-xs text-slate-500">Validating file format and size</p>
          </div>
        ) : (
          <>
            <div className="flex h-10 w-10 items-center justify-center rounded-full bg-white text-slate-600 shadow-xs ring-1 ring-slate-200">
              <svg
                className="h-5 w-5"
                fill="none"
                viewBox="0 0 24 24"
                strokeWidth="1.75"
                stroke="currentColor"
                aria-hidden="true"
              >
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  d="M3 16.5v2.25A2.25 2.25 0 0 0 5.25 21h13.5A2.25 2.25 0 0 0 21 18.75V16.5m-13.5-9L12 3m0 0 4.5 4.5M12 3v13.5"
                />
              </svg>
            </div>
            <p className="mt-3 text-sm font-medium text-slate-800">
              Drop an invoice here, or{" "}
              <span className="text-indigo-600 underline decoration-indigo-300 underline-offset-2">
                browse files
              </span>
            </p>
            <p className="mt-1 text-xs text-slate-500">
              Processing runs asynchronously across OCR, extraction, and vector indexing
            </p>
          </>
        )}
      </div>

      {feedback && (
        <div
          role="status"
          className={`mt-3 flex items-start justify-between gap-3 rounded-lg border px-3.5 py-2.5 text-xs ${
            feedback.type === "success"
              ? "border-emerald-200 bg-emerald-50 text-emerald-800"
              : "border-rose-200 bg-rose-50 text-rose-800"
          }`}
        >
          <p className="leading-relaxed">{feedback.message}</p>
          <button
            type="button"
            onClick={() => setFeedback(null)}
            className="shrink-0 font-medium opacity-70 hover:opacity-100"
            aria-label="Dismiss message"
          >
            Dismiss
          </button>
        </div>
      )}
    </section>
  );
}
