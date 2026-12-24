import { useQueryClient } from "@tanstack/react-query";
import { Eraser, Plus, SendHorizontal, Square } from "lucide-react";
import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import { useNavigate, useParams } from "react-router";

import { askStreaming, http } from "../api/client";
import { useClearConversation, useConversation, usePreferences } from "../api/hooks";
import type { Conversation, Mode, Preferences, QueryResult } from "../api/types";
import { KnowledgeBasePicker, NeedsKnowledgeBase } from "../components/knowledge-base-picker";
import {
  Button,
  Checkbox,
  ErrorNote,
  Loaded,
  NumberField,
  SelectField,
} from "../components/ui";
import { MODE_NAMES } from "../lib/format";
import { useSelectedKnowledgeBase } from "../lib/selection";
import { Answer } from "./answer";
import { ConversationList } from "./conversation-list";
import { EvidencePanel } from "./evidence-panel";

/** A question that is being answered, or whose answer failed. */
interface Pending {
  conversationId: string | undefined;
  question: string;
  text: string;
  error?: unknown;
}

interface Shown {
  query: QueryResult;
  label: number | null;
}

export default function ChatPage() {
  const selection = useSelectedKnowledgeBase();
  const preferences = usePreferences();
  return (
    <>
      <h1 className="sr-only">Chat</h1>
      <NeedsKnowledgeBase selection={selection}>
        {() => (
          <Loaded query={preferences}>
            {(defaults) => <Workspace selection={selection} defaults={defaults} />}
          </Loaded>
        )}
      </NeedsKnowledgeBase>
    </>
  );
}

function Workspace({
  selection,
  defaults,
}: {
  selection: ReturnType<typeof useSelectedKnowledgeBase>;
  defaults: Preferences;
}) {
  const { conversationId } = useParams();
  const navigate = useNavigate();
  const client = useQueryClient();
  const conversation = useConversation(conversationId);
  const clear = useClearConversation();
  const [mode, setMode] = useState<Mode>(defaults.mode);
  const [topK, setTopK] = useState(defaults.top_k);
  const [rerank, setRerank] = useState(defaults.rerank);
  const [pending, setPending] = useState<Pending | null>(null);
  const [shown, setShown] = useState<Shown | null>(null);
  const abort = useRef<AbortController | null>(null);
  useEffect(() => () => abort.current?.abort(), []);

  // A conversation opened by its address decides which knowledge base is used.
  const knowledgeBaseId = conversation.data?.knowledge_base_id ?? selection.id;
  const messages = conversationId ? (conversation.data?.messages ?? []) : [];
  const current = pending?.conversationId === conversationId ? pending : null;
  const answering = pending !== null && pending.error === undefined;
  const evidence = shown && messages.some((m) => m.query?.id === shown.query.id) ? shown : null;

  async function ask(question: string) {
    const controller = new AbortController();
    abort.current = controller;
    setPending({ conversationId, question, text: "" });
    try {
      let id = conversationId;
      if (!id) {
        const body = { knowledge_base_id: knowledgeBaseId };
        id = (await http.post<Conversation>("/conversations", body)).data.id;
        setPending({ conversationId: id, question, text: "" });
        void navigate(`/chat/${id}`, { replace: true });
      }
      const result = await askStreaming(
        {
          knowledge_base_id: knowledgeBaseId,
          conversation_id: id,
          question,
          mode,
          top_k: topK,
          rerank,
        },
        (text) => setPending((now) => now && { ...now, text: now.text + text }),
        controller.signal,
      );
      await client.invalidateQueries({ queryKey: ["conversations"] });
      void client.invalidateQueries({ queryKey: ["analytics"] });
      setPending(null);
      setShown({ query: result, label: result.citations[0]?.label ?? null });
    } catch (error) {
      if (controller.signal.aborted) setPending(null);
      else setPending((now) => now && { ...now, error });
    }
  }

  return (
    <div
      className={`grid gap-8 lg:grid-cols-[13rem_1fr] ${
        evidence ? "xl:grid-cols-[13rem_1fr_21rem]" : ""
      }`}
    >
      <div className="space-y-4 max-lg:max-h-56 max-lg:overflow-y-auto">
        <KnowledgeBasePicker
          selection={{
            ...selection,
            id: knowledgeBaseId,
            select: (id) => {
              void navigate(`/chat?kb=${id}`);
              selection.select(id);
            },
          }}
        />
        <Button icon={Plus} className="w-full" onClick={() => void navigate("/chat")}>
          New conversation
        </Button>
        <ConversationList knowledgeBaseId={knowledgeBaseId} currentId={conversationId} />
      </div>

      <div className="flex min-h-[calc(100dvh-10rem)] min-w-0 flex-col lg:min-h-[calc(100dvh-4.5rem)]">
        <div className="flex-1 space-y-3 pb-8">
          {conversationId && !current && conversation.data === undefined && (
            <Loaded query={conversation}>{() => null}</Loaded>
          )}
          {messages.length === 0 && !current && (!conversationId || conversation.data) && (
            <div className="max-w-[55ch] pt-10">
              <p className="text-2xl font-semibold" style={{ fontStretch: "112%" }}>
                Ask {selection.all.find((item) => item.id === knowledgeBaseId)?.name}
              </p>
              <p className="mt-2 text-muted">
                Answers use only the documents in this knowledge base and cite the passages they
                rest on. If the documents do not hold the answer, you are told so.
              </p>
            </div>
          )}
          {messages.map((message) =>
            message.role === "user" ? (
              <Question key={message.id}>{message.content}</Question>
            ) : message.query ? (
              <Answer
                key={message.id}
                query={message.query}
                selected={evidence?.query.id === message.query.id ? evidence.label : null}
                onCite={(label) => setShown({ query: message.query!, label })}
              />
            ) : (
              <p key={message.id} className="max-w-[70ch] whitespace-pre-wrap">
                {message.content}
              </p>
            ),
          )}
          {current && <PendingAnswer pending={current} onRetry={() => void ask(current.question)} />}
        </div>

        <div className="sticky bottom-0 bg-ground pt-2 pb-4">
          <Composer answering={answering} onAsk={ask} onStop={() => abort.current?.abort()} />
          <div className="mt-3 flex flex-wrap items-end gap-x-5 gap-y-3">
            <div className="w-32">
              <SelectField
                label="Search method"
                value={mode}
                onChange={(value) => setMode(value as Mode)}
                options={Object.entries(MODE_NAMES).map(([value, label]) => ({ value, label }))}
              />
            </div>
            <div className="w-24">
              <NumberField label="Passages" min={1} max={50} value={topK} onChange={setTopK} />
            </div>
            <Checkbox
              label="Rerank"
              checked={rerank}
              onChange={setRerank}
            />
            {messages.length > 0 && (
              <Button
                variant="quiet"
                icon={Eraser}
                className="ml-auto"
                busy={clear.isPending}
                disabled={answering}
                onClick={() => clear.mutate(conversationId!)}
              >
                Clear history
              </Button>
            )}
          </div>
          <ErrorNote error={clear.error} />
        </div>
      </div>

      {evidence && (
        <EvidencePanel
          key={evidence.query.id}
          query={evidence.query}
          selected={evidence.label}
          onClose={() => setShown(null)}
        />
      )}
    </div>
  );
}

function Question({ children }: { children: string }) {
  return (
    <p className="max-w-[60ch] pt-7 text-xl font-semibold first:pt-0 wrap-anywhere whitespace-pre-wrap">
      {children}
    </p>
  );
}

function PendingAnswer({ pending, onRetry }: { pending: Pending; onRetry: () => void }) {
  const end = useRef<HTMLDivElement>(null);
  useEffect(() => {
    end.current?.scrollIntoView({ block: "nearest" });
  }, [pending.text]);
  return (
    <>
      <Question>{pending.question}</Question>
      {pending.error !== undefined ? (
        <ErrorNote error={pending.error} onRetry={onRetry} />
      ) : pending.text ? (
        <p className="max-w-[70ch] leading-relaxed wrap-anywhere whitespace-pre-wrap">
          {pending.text}
        </p>
      ) : (
        <p role="status" className="text-muted">
          Searching the documents
        </p>
      )}
      <div ref={end} className="scroll-mb-48" />
    </>
  );
}

function Composer({
  answering,
  onAsk,
  onStop,
}: {
  answering: boolean;
  onAsk: (question: string) => Promise<void>;
  onStop: () => void;
}) {
  const [text, setText] = useState("");
  const question = text.trim();

  function submit(event?: FormEvent) {
    event?.preventDefault();
    if (!question || answering) return;
    setText("");
    void onAsk(question);
  }

  function onKeyDown(event: KeyboardEvent) {
    // Enter also confirms a word when typing Chinese or Japanese.
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      submit();
    }
  }

  return (
    <form onSubmit={submit} className="flex items-end gap-2">
      <textarea
        aria-label="Question"
        placeholder="Ask about your documents"
        rows={2}
        maxLength={2000}
        className="field resize-none"
        value={text}
        onChange={(event) => setText(event.target.value)}
        onKeyDown={onKeyDown}
      />
      {answering ? (
        <Button icon={Square} onClick={onStop}>
          Stop
        </Button>
      ) : (
        <Button type="submit" variant="primary" icon={SendHorizontal} disabled={!question}>
          Ask
        </Button>
      )}
    </form>
  );
}
