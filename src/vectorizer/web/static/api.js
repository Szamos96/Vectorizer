/** Calls to the local server. */

export class OutdatedError extends Error {}

async function request(path, options) {
  let response;
  try {
    response = await fetch(path, options);
  } catch (error) {
    if (error.name === "AbortError") throw new OutdatedError();
    throw new Error("The server does not answer. Is it still running?");
  }
  if (response.status === 409) throw new OutdatedError();
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    const detail = typeof body.detail === "string" ? body.detail : "Something went wrong";
    throw new Error(detail);
  }
  return response.json();
}

export const getStages = () => request("/api/stages");

export function openImage(file) {
  const body = new FormData();
  body.append("file", file);
  return request("/api/images", { method: "POST", body });
}

export const runStage = (imageId, stage, revision, params, signal) =>
  request(`/api/images/${imageId}/run`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ stage, revision, params }),
    signal,
  });

export const originalUrl = (imageId) => `/api/images/${imageId}/original.png`;
export const viewUrl = (imageId, result, number) =>
  `/api/images/${imageId}/${result.stage}/${result.key}/view/${number}`;
export const pictureUrl = (imageId, result, kind) =>
  `/api/images/${imageId}/${result.stage}/${result.key}/${kind}.png`;
