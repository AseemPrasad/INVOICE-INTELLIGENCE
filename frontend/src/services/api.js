export const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || "http://localhost:8000"
).replace(/\/+$/, "");

export class ApiError extends Error {
  constructor(message, { status = null, isNetworkError = false } = {}) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.isNetworkError = isNetworkError;
  }
}

async function parseErrorMessage(response) {
  try {
    const data = await response.json();
    if (typeof data?.detail === "string" && data.detail.trim()) {
      return data.detail.trim();
    }
    if (Array.isArray(data?.detail) && data.detail.length > 0) {
      const first = data.detail[0];
      if (typeof first?.msg === "string") {
        return first.msg.replace(/^Value error,\s*/i, "");
      }
    }
    if (typeof data?.message === "string" && data.message.trim()) {
      return data.message.trim();
    }
  } catch {
    // Non-JSON error body
  }
  return `Request failed with status ${response.status}.`;
}

async function request(path, options = {}) {
  let response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, options);
  } catch {
    throw new ApiError(
      `Unable to connect to the backend at ${API_BASE_URL}. Please ensure the FastAPI server is running.`,
      { isNetworkError: true }
    );
  }

  if (!response.ok) {
    const message = await parseErrorMessage(response);
    throw new ApiError(message, { status: response.status });
  }

  return response.json();
}

export async function fetchInvoices() {
  return request("/api/invoices", {
    method: "GET",
    headers: { Accept: "application/json" },
  });
}

export async function uploadInvoice(file) {
  const formData = new FormData();
  formData.append("file", file);

  return request("/api/invoices/upload", {
    method: "POST",
    body: formData,
    headers: { Accept: "application/json" },
  });
}

export async function askInvoices(question) {
  return request("/api/ask", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "application/json",
    },
    body: JSON.stringify({ question }),
  });
}
