const JSON_HEADERS = {
  "Content-Type": "application/json",
};

async function request(path, options = {}) {
  let response;

  try {
    response = await fetch(path, {
      cache: "no-store",
      headers: JSON_HEADERS,
      signal: AbortSignal.timeout(15000),
      ...options,
    });
  } catch {
    throw new Error(
      "Tidak dapat terhubung ke server. Pastikan backend FastAPI sedang berjalan.",
    );
  }

  const contentType = response.headers.get("content-type") || "";
  const data = contentType.includes("application/json")
    ? await response.json()
    : null;

  if (!response.ok) {
    const detail = data?.detail;

    let message = `Permintaan gagal (${response.status}).`;

    if (typeof detail === "string") {
      message = detail;
    } else if (Array.isArray(detail)) {
      message = detail.map((item) => item.msg).join(", ");
    }

    throw new Error(message);
  }

  return data;
}

export function getHealth() {
  return request("/api/health");
}

export function predictSentiment(text) {
  return request("/api/predict", {
    method: "POST",
    body: JSON.stringify({ text }),
  });
}

export function getMonitoringSummary() {
  return request("/api/monitoring/summary");
}

export function getMonitoringHistory(limit = 8) {
  return request(`/api/monitoring/history?limit=${limit}`);
}
