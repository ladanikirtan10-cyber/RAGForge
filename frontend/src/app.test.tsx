import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { AxiosError, type InternalAxiosRequestConfig } from "axios";
import { MemoryRouter } from "react-router";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { http, session } from "./api/client";
import { App } from "./app";

type Handler = (config: InternalAxiosRequestConfig) => unknown;

/** Stands in for the API. An unexpected request fails the way a missing route would. */
let routes: Record<string, Handler | object>;

const failure = (status: number, code: string, message: string) => ({
  status,
  data: { error: { code, message } },
});

const PASSAGE = {
  chunk_id: "c1",
  text: "The arm needs oil every 500 hours.",
  source_name: "manual.pdf",
  page_start: 2,
  page_end: 2,
  original_rank: 1,
  final_rank: 1,
  selected: true,
  vector_rank: 1,
  vector_score: 0.5,
  bm25_rank: 2,
  bm25_score: 1.5,
  rrf_score: 0.03,
  rerank_score: 7,
  term_scores: { oil: 1.5 },
  explanation: "Vector rank 1 + BM25 rank 2",
  in_context: true,
  context_label: 1,
  excluded_reason: null,
};
const ANSWER = {
  id: "q1",
  knowledge_base_id: "kb1",
  conversation_id: "conv1",
  question: "How often does the arm need oil?",
  search_query: "How often does the arm need oil?",
  mode: "hybrid",
  top_k: 5,
  reranked: true,
  model: "m",
  status: "answered",
  answer: "Every 500 hours [1].",
  citations: [{ label: 1, chunk_id: "c1", document_id: "d1", source_name: "manual.pdf" }],
  invalid_labels: [],
  context_tokens: 12,
  timings_ms: { retrieval: 5, reranking: 50, generation: 900 },
  latency_ms: 955,
  created_at: "2026-01-01T00:00:00Z",
};

beforeEach(() => {
  routes = {
    "get /auth/me": { id: "u", email: "ada@example.com" },
    "get /health": { status: "ok", database: "ok", engine: "ready" },
    "get /knowledge-bases": [
      {
        id: "kb1",
        name: "Manuals",
        description: "",
        chunking_strategy: "recursive",
        chunk_size: 800,
        chunk_overlap: 0,
        document_count: 1,
        chunk_count: 1,
      },
    ],
    "get /settings/preferences": { mode: "hybrid", top_k: 5, rerank: true },
    "get /settings": { supported_formats: ["pdf", "txt"], max_file_mb: 50, llm: {} },
    "get /conversations": { items: [], total: 0, limit: 20, offset: 0 },
    "get /documents": { items: [], total: 0, limit: 20, offset: 0 },
  };
  http.defaults.adapter = async (config) => {
    const route = routes[`${config.method} ${config.url}`];
    const found = typeof route === "function" ? (route as Handler)(config) : route;
    const failed = (found ?? failure(404, "not_found", `No ${config.url}`)) as {
      status?: number;
      data?: unknown;
    };
    const isError = typeof failed.status === "number";
    const response = {
      data: isError ? failed.data : found,
      status: isError ? failed.status! : 200,
      statusText: "",
      headers: {},
      config,
    };
    if (isError) throw new AxiosError("failed", "ERR", config, null, response);
    return response;
  };
});

afterEach(() => vi.unstubAllGlobals());

function open(path: string) {
  session.start("token");
  render(
    <MemoryRouter initialEntries={[path]}>
      <App />
    </MemoryRouter>,
  );
  return userEvent.setup();
}

it("asks to log in, explains a refusal, and then opens the workspace", async () => {
  const user = userEvent.setup();
  render(
    <MemoryRouter initialEntries={["/knowledge"]}>
      <App />
    </MemoryRouter>,
  );
  routes["post /auth/login"] = failure(401, "invalid_credentials", "The password is wrong.");
  await user.type(screen.getByLabelText("Email"), "ada@example.com");
  await user.type(screen.getByLabelText("Password"), "secret");
  await user.click(screen.getByRole("button", { name: "Log in" }));
  expect(await screen.findByRole("alert")).toHaveTextContent("The password is wrong.");

  routes["post /auth/login"] = { access_token: "new" };
  await user.click(screen.getByRole("button", { name: "Log in" }));
  expect(await screen.findByRole("heading", { name: "Manuals" })).toBeInTheDocument();
  expect(session.token).toBe("new");
});

it("returns to the login when the session has expired", async () => {
  routes["get /knowledge-bases"] = failure(401, "not_authenticated", "Log in again.");
  open("/knowledge");
  expect(await screen.findByRole("button", { name: "Log in" })).toBeInTheDocument();
});

it("shows the answer while it is written, then its checked sources", async () => {
  let push!: (text: string) => void;
  let finish!: () => void;
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      push = (text) => controller.enqueue(new TextEncoder().encode(text));
      finish = () => controller.close();
    },
  });
  http.defaults.baseURL = "http://localhost/api";
  vi.stubGlobal("fetch", async () => new Response(stream));
  routes["post /conversations"] = { id: "conv1", knowledge_base_id: "kb1" };
  routes["get /query/q1/retrieval"] = { passages: [PASSAGE] };
  const messages: object[] = [];
  routes["get /conversations/conv1"] = () => ({ id: "conv1", knowledge_base_id: "kb1", messages });

  const user = open("/chat");
  await user.type(await screen.findByLabelText("Question"), `${ANSWER.question}{Enter}`);
  expect(await screen.findByText("Searching the documents")).toBeInTheDocument();
  push('event: token\ndata: {"text":"Every 500 "}\n\n');
  expect(await screen.findByText("Every 500")).toBeInTheDocument();

  messages.push(
    { id: 1, role: "user", content: ANSWER.question, query: null },
    { id: 2, role: "assistant", content: ANSWER.answer, query: ANSWER },
  );
  push(`event: result\ndata: ${JSON.stringify(ANSWER)}\n\n`);
  finish();
  const cite = await screen.findByRole("button", { name: "Show source 1" });
  expect(cite).toHaveAttribute("aria-pressed", "true");
  const evidence = await screen.findByRole("complementary", { name: "Evidence" });
  expect(await within(evidence).findByText(PASSAGE.text)).toBeInTheDocument();
  expect(within(evidence).getByText(/The model saw these passages/)).toBeInTheDocument();
  expect(screen.getAllByText(ANSWER.question)).toHaveLength(1);
});

it("does not claim that the model saw passages when it was not asked", async () => {
  const query = {
    ...ANSWER,
    status: "insufficient_evidence",
    answer: "Not enough information.",
    citations: [],
    timings_ms: { retrieval: 5 },
  };
  routes["get /query/q1/retrieval"] = { passages: [PASSAGE] };
  routes["get /conversations/conv1"] = {
    id: "conv1",
    knowledge_base_id: "kb1",
    messages: [{ id: 2, role: "assistant", content: "", query }],
  };
  const user = open("/chat/conv1");
  await user.click(await screen.findByRole("button", { name: "Show evidence" }));
  expect(await screen.findByText(/so the model was not asked/)).toBeInTheDocument();
  expect(screen.queryByText(/The model saw/)).not.toBeInTheDocument();
});

it("keeps a question whose answer failed, and offers to ask again", async () => {
  http.defaults.baseURL = "http://localhost/api";
  const error = '{"error":{"code":"llm_unavailable","message":"Ollama is not running."}}';
  const fetch = vi.fn(async () => new Response(error, { status: 503 }));
  vi.stubGlobal("fetch", fetch);
  routes["post /conversations"] = { id: "conv1", knowledge_base_id: "kb1" };
  routes["get /conversations/conv1"] = { id: "conv1", knowledge_base_id: "kb1", messages: [] };
  const user = open("/chat");
  await user.type(await screen.findByLabelText("Question"), "Oil?{Enter}");
  expect(await screen.findByRole("alert")).toHaveTextContent("Ollama is not running.");
  expect(screen.getByText("Oil?")).toBeInTheDocument();
  await user.click(screen.getByRole("button", { name: "Try again" }));
  await waitFor(() => expect(fetch).toHaveBeenCalledTimes(2));
});

it("uploads several files and says which one was refused", async () => {
  routes["post /documents/upload"] = (config: InternalAxiosRequestConfig) => {
    const file = (config.data as FormData).get("file") as File;
    return file.name === "twice.txt"
      ? failure(409, "duplicate_document", "Already there.")
      : { id: "d" };
  };
  const user = open("/knowledge");
  const input = await screen.findByLabelText(/Upload documents/);
  await user.upload(input, [new File(["a"], "twice.txt"), new File(["b"], "new.txt")]);
  expect(await screen.findByText("Already there.")).toBeInTheDocument();
  await waitFor(() => expect(screen.queryByText(/new\.txt/)).not.toBeInTheDocument());
});

it("compares the methods without reranking", async () => {
  const sent: { mode: string; rerank: boolean }[] = [];
  routes["post /query"] = (config: InternalAxiosRequestConfig) => {
    const body = JSON.parse(config.data as string);
    sent.push(body);
    routes[`get /query/${body.mode}/retrieval`] = {
      mode: body.mode,
      passages: [PASSAGE],
      timings_ms: { retrieval: 3 },
    };
    return { id: body.mode };
  };
  const user = open("/explorer");
  await user.type(await screen.findByLabelText("Question"), "Oil?");
  await user.click(screen.getByLabelText("Compare all"));
  await user.click(screen.getByRole("button", { name: "Search" }));
  expect(await screen.findByText("similarity 0.500")).toBeInTheDocument();
  expect(screen.getByText("BM25 1.50")).toBeInTheDocument();
  expect(sent.map((body) => [body.mode, body.rerank])).toEqual([
    ["vector", false],
    ["bm25", false],
    ["hybrid", false],
  ]);
});

it("offers a way out when the server fails", async () => {
  routes["get /analytics/overview"] = failure(500, "internal_error", "Something went wrong.");
  const user = open("/");
  expect(await screen.findByRole("alert")).toHaveTextContent("Something went wrong.");
  routes["get /analytics/overview"] = {
    knowledge_bases: 0,
    documents: 0,
    chunks: 0,
    queries: 0,
    average_latency_ms: null,
    documents_by_status: {},
    strategy_usage: {},
    recent_activity: [],
  };
  await user.click(screen.getByRole("button", { name: "Try again" }));
  expect(await screen.findByText("Start with a knowledge base")).toBeInTheDocument();
});
