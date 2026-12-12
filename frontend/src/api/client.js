const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000').replace(/\/$/, '');

async function requestJson(path, options = {}) {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    headers: {
      'Content-Type': 'application/json',
      ...(options.headers || {}),
    },
    ...options,
  });

  let data = null;
  try {
    data = await response.json();
  } catch {
    data = null;
  }

  if (!response.ok) {
    const message =
      (data && (data.message || data.detail?.[0]?.msg || data.detail)) ||
      `Request failed with HTTP ${response.status}`;
    const details = data && data.details ? ` (${data.details})` : '';
    const err = new Error(`${message}${details}`);
    err.status = response.status;
    err.code = data?.error || 'api_error';
    throw err;
  }

  return data;
}

export function fetchHealth() {
  return requestJson('/api/health');
}

export function startResearchRun(payload) {
  return requestJson('/api/research', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export function fetchResearchRuns() {
  return requestJson('/api/research');
}

export function fetchResearchRun(runId) {
  return requestJson(`/api/research/${encodeURIComponent(runId)}`);
}

export function updateIeeePaper(runId, payload) {
  return requestJson(`/api/research/${encodeURIComponent(runId)}/ieee`, {
    method: 'PUT',
    body: JSON.stringify(payload),
  });
}

export function regenerateIeeePaper(runId, authorDetails) {
  return requestJson(`/api/research/${encodeURIComponent(runId)}/ieee/regenerate`, {
    method: 'POST',
    body: JSON.stringify(authorDetails),
  });
}
