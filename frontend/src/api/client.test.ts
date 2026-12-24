import { afterEach, describe, expect, it, vi } from "vitest";

import { askStreaming, http, messageOf, readEvents, session } from "./client";

function streamOf(...pieces: (string | Uint8Array)[]) {
  const encoder = new TextEncoder();
  return new ReadableStream<Uint8Array>({
    start(controller) {
      for (const piece of pieces) {
        controller.enqueue(typeof piece === "string" ? encoder.encode(piece) : piece);
      }
      controller.close();
    },
  });
}

// Node's fetch, unlike a browser's, does not know what a relative address is relative to.
http.defaults.baseURL = "http://localhost/api";

const REQUEST = { knowledge_base_id: "kb", question: "q" };
const respond = (body: BodyInit, status = 200) =>
  vi.stubGlobal("fetch", vi.fn(async () => new Response(body, { status })));

afterEach(() => vi.unstubAllGlobals());

describe("readEvents", () => {
  it("joins events that arrive in pieces, even inside a letter", async () => {
    const bytes = new TextEncoder().encode('event: token\ndata: {"text":"Öl"}\n\nevent: result\n');
    const cut = bytes.indexOf(0xc3) + 1;
    const events = [];
    for await (const event of readEvents(
      streamOf(bytes.slice(0, cut), bytes.slice(cut), "data: {}\n\n"),
    )) {
      events.push(event);
    }
    expect(events).toEqual([
      { event: "token", data: '{"text":"Öl"}' },
      { event: "result", data: "{}" },
    ]);
  });
});

describe("askStreaming", () => {
  it("passes on the text and returns the checked result", async () => {
    respond(
      streamOf(
        'event: token\ndata: {"text":"Every "}\n\nevent: token\ndata: {"text":"day"}\n\n',
        'event: result\ndata: {"id":"1","answer":"Every day"}\n\n',
      ),
    );
    const pieces: string[] = [];
    const result = await askStreaming(REQUEST, (text) => pieces.push(text));
    expect(pieces).toEqual(["Every ", "day"]);
    expect(result.answer).toBe("Every day");
  });

  it("reports an error sent in the middle of an answer", async () => {
    respond(streamOf('event: error\ndata: {"code":"llm_failed","message":"The model stopped."}\n\n'));
    await expect(askStreaming(REQUEST, () => {})).rejects.toThrow("The model stopped.");
  });

  it("reports a refusal before the answer starts", async () => {
    respond('{"error":{"code":"rate_limited","message":"Too many requests."}}', 429);
    await expect(askStreaming(REQUEST, () => {})).rejects.toMatchObject({
      code: "rate_limited",
      message: "Too many requests.",
    });
  });

  it("does not take a cut connection for an answer", async () => {
    respond(streamOf('event: token\ndata: {"text":"Every "}\n\n'));
    await expect(askStreaming(REQUEST, () => {})).rejects.toThrow("connection was lost");
  });
});

describe("errors", () => {
  it("ends the session when the login has expired", async () => {
    session.start("old");
    respond('{"error":{"code":"not_authenticated","message":"Log in again."}}', 401);
    await expect(http.get("/x", { adapter: "fetch" })).rejects.toThrow("Log in again.");
    expect(session.token).toBeNull();
  });

  it("keeps the session after a wrong password", async () => {
    session.start("current");
    respond('{"error":{"code":"invalid_credentials","message":"Wrong."}}', 401);
    await expect(http.get("/x", { adapter: "fetch" })).rejects.toThrow("Wrong.");
    expect(session.token).toBe("current");
  });

  it("explains a server that is not there", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => Promise.reject(new TypeError("Failed to fetch"))));
    const error = await http.get("/x", { adapter: "fetch" }).catch((e: unknown) => e);
    expect(messageOf(error)).toContain("cannot be reached");
    respond("<html>Bad gateway</html>", 502);
    const proxy = await http.get("/x", { adapter: "fetch" }).catch((e: unknown) => e);
    expect(messageOf(proxy)).toContain("not running");
  });
});
