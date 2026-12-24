import axios, { AxiosError } from "axios";

import type { QueryRequest, QueryResult } from "./types";

const TOKEN_KEY = "ragforge.token";

/** An error the API explained, or a failure to reach it. */
export class ApiError extends Error {
  constructor(
    readonly code: string,
    message: string,
    readonly status?: number,
  ) {
    super(message);
  }
}

export const session = {
  get token() {
    return localStorage.getItem(TOKEN_KEY);
  },
  start(token: string) {
    localStorage.setItem(TOKEN_KEY, token);
    window.dispatchEvent(new Event("session"));
  },
  end() {
    localStorage.removeItem(TOKEN_KEY);
    window.dispatchEvent(new Event("session"));
  },
};

export const http = axios.create({ baseURL: "/api" });

http.interceptors.request.use((config) => {
  if (session.token) config.headers.Authorization = `Bearer ${session.token}`;
  return config;
});

http.interceptors.response.use(undefined, async (error: AxiosError) => {
  const failure = await explain(error);
  if (failure.code === "not_authenticated") session.end();
  throw failure;
});

async function explain(error: AxiosError): Promise<ApiError> {
  if (!error.response) {
    return new ApiError("unreachable", "The server cannot be reached. Check that it is running.");
  }
  const { status } = error.response;
  let data: unknown = error.response.data;
  if (data instanceof ReadableStream) data = await new Response(data).text();
  if (data instanceof Blob) data = await data.text();
  if (typeof data === "string") {
    try {
      data = JSON.parse(data);
    } catch {
      data = null;
    }
  }
  const body = (data as { error?: { code: string; message: string } } | null)?.error;
  if (body) return new ApiError(body.code, body.message, status);
  if (status >= 502 && status <= 504) {
    return new ApiError("unreachable", "The server is not running or still starting.", status);
  }
  return new ApiError("unknown", `The server answered with status ${status}.`, status);
}

/** Return what to show a person about any error. */
export function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : "Something went wrong.";
}

/** Split a server-sent event stream into events. Pieces may end anywhere, even inside a letter. */
export async function* readEvents(
  stream: ReadableStream<Uint8Array>,
): AsyncGenerator<{ event: string; data: string }> {
  const reader = stream.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    for (;;) {
      const { done, value } = await reader.read();
      buffer += decoder.decode(value, { stream: !done });
      const blocks = buffer.split("\n\n");
      buffer = blocks.pop() ?? "";
      for (const block of blocks) {
        const lines = block.split("\n");
        const read = (name: string) =>
          lines
            .filter((line) => line.startsWith(`${name}: `))
            .map((line) => line.slice(name.length + 2))
            .join("\n");
        yield { event: read("event"), data: read("data") };
      }
      if (done) return;
    }
  } finally {
    await reader.cancel().catch(() => undefined);
  }
}

/** Ask a question, passing on the answer while it is written. */
export async function askStreaming(
  request: QueryRequest,
  onText: (text: string) => void,
  signal?: AbortSignal,
): Promise<QueryResult> {
  const response = await http.post<ReadableStream<Uint8Array>>("/query/stream", request, {
    adapter: "fetch",
    responseType: "stream",
    signal,
  });
  for await (const { event, data } of readEvents(response.data)) {
    const body = JSON.parse(data);
    if (event === "token") onText(body.text);
    if (event === "result") return body;
    if (event === "error") throw new ApiError(body.code, body.message);
  }
  throw new ApiError("unreachable", "The connection was lost before the answer was complete.");
}

/** Save a file the API sends. A plain link could not carry the login. */
export async function download(path: string, params: Record<string, string>): Promise<void> {
  const response = await http.get<Blob>(path, { params, responseType: "blob" });
  const disposition = String(response.headers["content-disposition"] ?? "");
  const link = document.createElement("a");
  link.href = URL.createObjectURL(response.data);
  link.download = /filename="([^"]+)"/.exec(disposition)?.[1] ?? "report";
  link.click();
  URL.revokeObjectURL(link.href);
}
