const clientId = "studio-preview";

function base64Url(bytes) {
  return btoa(String.fromCharCode(...bytes)).replaceAll("+", "-").replaceAll("/", "_").replace(/=+$/, "");
}

async function postJson(url, payload) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const result = await response.json();
  if (!response.ok) {
    throw new Error(typeof result.detail === "string" ? result.detail : "Studio authorization failed.");
  }
  return result;
}

export async function connectMcpPreview(boardHandle, scopes, ttl = 900) {
  const verifier = base64Url(crypto.getRandomValues(new Uint8Array(32)));
  const challenge = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(verifier));
  const ownerGrant = await postJson("/api/mcp/oauth/authorize", {
    client_id: clientId,
    board_handle: boardHandle,
    code_challenge_method: "S256",
    code_challenge: base64Url(new Uint8Array(challenge)),
    scopes,
    ttl_s: ttl,
  });
  const clientGrant = await postJson("/api/mcp/oauth/token", {
    client_id: clientId,
    board_handle: boardHandle,
    code: ownerGrant.code,
    code_verifier: verifier,
    grant_type: "authorization_code",
  });
  return { token: clientGrant.access_token, expiresAt: Date.now() + clientGrant.expires_in * 1000 };
}

export function decideMcpPreview(boardHandle, challengeId, approved) {
  return postJson(
    `/api/mcp/board/${encodeURIComponent(boardHandle)}/approvals/${encodeURIComponent(challengeId)}`,
    { approved },
  );
}
