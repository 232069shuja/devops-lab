/** Small JSON client for the PHP API. No Angular imports, so node --test can load it directly. */
export class ApiError extends Error {
  readonly status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

export interface ApiOptions {
  body?: unknown;
  token?: string | null;
  timeoutMs?: number;
}

export async function callApi<T>(base: string, path: string, options: ApiOptions = {}): Promise<T> {
  const headers: Record<string, string> = {};
  if (options.body !== undefined) headers['Content-Type'] = 'application/json';
  if (options.token) headers['Authorization'] = `Bearer ${options.token}`;
  const res = await fetch(base.replace(/\/+$/, '') + path, {
    method: options.body === undefined ? 'GET' : 'POST',
    headers,
    body: options.body === undefined ? undefined : JSON.stringify(options.body),
    signal: AbortSignal.timeout(options.timeoutMs ?? 15000),
  });
  const json = (await res.json().catch(() => null)) as { error?: string } | null;
  if (!res.ok) throw new ApiError(json?.error ?? `Server answered ${res.status}`, res.status);
  // A static host answers unknown paths with an HTML page, which is not our API.
  if (json === null) throw new ApiError('The server did not answer with JSON', res.status);
  return json as T;
}
