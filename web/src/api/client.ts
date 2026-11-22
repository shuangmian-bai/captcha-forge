/** 同源相对路径调用后端；token 存 localStorage，请求时以 X-API-Token 带上。 */

const TOKEN_KEY = "captchaforge.token";

export function getToken(): string {
  return localStorage.getItem(TOKEN_KEY) ?? "";
}

export function setToken(token: string): void {
  if (token) {
    localStorage.setItem(TOKEN_KEY, token);
  } else {
    localStorage.removeItem(TOKEN_KEY);
  }
}

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;

  constructor(status: number, code: string, message: string) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers);
  headers.set("Accept", "application/json");
  if (init?.body && !(init.body instanceof FormData)) {
    headers.set("Content-Type", "application/json");
  }
  const token = getToken();
  if (token) {
    headers.set("X-API-Token", token);
  }
  const response = await fetch(path, { ...init, headers });
  const text = await response.text();
  const payload = text ? (JSON.parse(text) as Record<string, unknown>) : {};
  if (!response.ok) {
    const detail = typeof payload.detail === "string" ? payload.detail : `HTTP ${response.status}`;
    throw new ApiError(response.status, String(payload.code ?? "error"), detail);
  }
  return payload as T;
}

export const api = {
  catalog: () => request<import("./types").Catalog>("/api/v1/catalog"),
  solve: (body: unknown) =>
    request<import("./types").SolveResponse>("/api/v1/solve", { method: "POST", body: JSON.stringify(body) }),
  feedback: (body: unknown) => request<{ ok: boolean }>("/api/v1/feedback", { method: "POST", body: JSON.stringify(body) }),
  datasets: () => request<{ ok: boolean; datasets: import("./types").DatasetInfo[] }>("/api/v1/datasets"),
  train: (body: unknown) =>
    request<{ ok: boolean; task: import("./types").TaskRecord }>("/api/v1/train", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  task: (id: string) => request<{ ok: boolean; task: import("./types").TaskRecord }>(`/api/v1/tasks/${id}`),
  reloadCatalog: () => request<{ ok: boolean; types: string[]; solvers: number }>("/api/v1/catalog/reload", { method: "POST" }),
  solveUpload: (form: FormData) =>
    request<import("./types").SolveResponse>("/api/v1/solve/upload", { method: "POST", body: form }),
};
