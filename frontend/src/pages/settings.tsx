import { RefreshCw } from "lucide-react";
import { useState, type FormEvent, type ReactNode } from "react";

import {
  useHealth,
  useKnowledgeBases,
  useModels,
  usePreferences,
  useReindexKnowledgeBase,
  useSavePreferences,
  useSettings,
} from "../api/hooks";
import type { KnowledgeBase, Mode, Models, Preferences, Settings } from "../api/types";
import {
  Button,
  Checkbox,
  Choices,
  ErrorNote,
  Loaded,
  MethodName,
  NumberField,
  PageHeader,
  Section,
  SelectField,
} from "../components/ui";
import { count, plural } from "../lib/format";

const MODES: Mode[] = ["vector", "bm25", "hybrid"];

export default function SettingsPage() {
  const preferences = usePreferences();
  const settings = useSettings();
  const models = useModels();
  return (
    <>
      <PageHeader title="Settings">
        Your defaults for searches and answers, and how this server is set up.
      </PageHeader>
      <div className="grid gap-x-14 lg:grid-cols-[3fr_2fr]">
        <Section title="Searches and answers">
          <Loaded query={preferences}>
            {(data) => (
              <PreferencesForm
                initial={data}
                models={models.data}
                server={settings.data}
              />
            )}
          </Loaded>
        </Section>
        <Loaded query={settings}>
          {(data) => (
            <div>
              <ServerSettings settings={data} models={models.data} />
              <IndexManagement vectors={data.index.vectors} />
            </div>
          )}
        </Loaded>
      </div>
    </>
  );
}

function PreferencesForm({
  initial,
  models,
  server,
}: {
  initial: Preferences;
  models: Models | undefined;
  server: Settings | undefined;
}) {
  const [values, setValues] = useState(initial);
  const save = useSavePreferences();
  const set = (fields: Partial<Preferences>) => {
    save.reset();
    setValues({ ...values, ...fields });
  };

  function submit(event: FormEvent) {
    event.preventDefault();
    save.mutate(values);
  }

  const available = new Set([...(models?.models ?? []), ...(values.model ? [values.model] : [])]);
  return (
    <form onSubmit={submit} className="space-y-6">
      <Choices
        label="Search method"
        value={values.mode}
        onChange={(mode) => set({ mode })}
        options={MODES.map((mode) => ({ value: mode, label: <MethodName method={mode} /> }))}
      />
      <div className="grid gap-5 sm:grid-cols-2">
        <NumberField
          label="Results"
          hint="Passages kept from each search"
          min={1}
          max={50}
          value={values.top_k}
          onChange={(top_k) => set({ top_k })}
        />
        <NumberField
          label="Candidates"
          hint="Passages each method proposes"
          min={1}
          max={200}
          value={values.candidate_k}
          onChange={(candidate_k) => set({ candidate_k })}
        />
        <NumberField
          label="Fusion constant k"
          hint="Higher values make the top ranks count less in hybrid search"
          min={0}
          max={1000}
          value={values.rrf_k}
          onChange={(rrf_k) => set({ rrf_k })}
        />
        <NumberField
          label="Smallest similarity"
          hint="Without reranking, weaker passages are not used as evidence"
          min={-1}
          max={1}
          step={0.01}
          value={values.min_similarity}
          onChange={(min_similarity) => set({ min_similarity })}
        />
      </div>
      <Checkbox
        label="Rerank results with the cross-encoder"
        checked={values.rerank}
        onChange={(rerank) => set({ rerank })}
      />
      {values.rerank && (
        <div className="grid gap-5 sm:grid-cols-2">
          <NumberField
            label="Passages to rerank"
            hint="More takes proportionally longer"
            min={1}
            max={100}
            value={values.rerank_candidates}
            onChange={(rerank_candidates) => set({ rerank_candidates })}
          />
          <NumberField
            label="Smallest reranking score"
            hint="Weaker passages are not used as evidence"
            min={-20}
            max={20}
            step={0.1}
            value={values.min_rerank_score}
            onChange={(min_rerank_score) => set({ min_rerank_score })}
          />
        </div>
      )}
      <div className="grid gap-5 sm:grid-cols-2">
        <NumberField
          label="Evidence budget"
          hint="Tokens of passages given to the model, at most"
          min={50}
          max={100000}
          value={values.max_context_tokens}
          onChange={(max_context_tokens) => set({ max_context_tokens })}
        />
        <NumberField
          label="Temperature"
          hint="0 keeps answers close to the evidence"
          min={0}
          max={2}
          step={0.05}
          value={values.temperature}
          onChange={(temperature) => set({ temperature })}
        />
        {server?.llm.provider === "ollama" && (
          <SelectField
            label="Language model"
            value={values.model ?? ""}
            onChange={(model) => set({ model: model || null })}
            options={[
              { value: "", label: `Server default (${server.llm.model})` },
              ...[...available].map((name) => ({ value: name, label: name })),
            ]}
          />
        )}
      </div>
      <ErrorNote error={save.error} />
      <div className="flex items-center gap-4">
        <Button type="submit" variant="primary" busy={save.isPending}>
          Save changes
        </Button>
        <span role="status" className="text-sm text-muted">
          {save.isSuccess && "Changes saved"}
        </span>
      </div>
    </form>
  );
}

function Facts({ rows }: { rows: [string, ReactNode][] }) {
  return (
    <dl className="divide-y divide-line/60 text-sm">
      {rows.map(([label, value]) => (
        <div key={label} className="flex justify-between gap-6 py-2">
          <dt className="text-muted">{label}</dt>
          <dd className="text-right wrap-anywhere">{value}</dd>
        </div>
      ))}
    </dl>
  );
}

function ServerSettings({
  settings,
  models,
}: {
  settings: Settings;
  models: Models | undefined;
}) {
  const health = useHealth();
  const { embedding, llm } = settings;
  const provider = llm.provider === "ollama" ? "Ollama (local)" : "OpenAI-compatible API";
  return (
    <Section title="Server">
      <p className="mb-3 text-sm text-muted">
        Set with environment variables when the server starts.
      </p>
      <Facts
        rows={[
          ["Embedding model", embedding.model],
          ["Vector dimension", embedding.dimension ?? "not loaded yet"],
          ["Longest input", embedding.max_tokens ? `${embedding.max_tokens} tokens` : "–"],
          ["Reranking model", settings.reranker_model],
          ["Language model", llm.model],
          ["Provider", provider],
          ["Provider address", llm.base_url],
          ["Provider state", models ? (models.available ? "reachable" : "not reachable") : "–"],
          ["BM25 k1 and b", `${settings.bm25_k1} and ${settings.bm25_b}`],
          ["Largest upload", `${settings.max_file_mb} MB`],
          ["Database", health.data?.database ?? "–"],
          ["Search engine", settings.index.engine],
          ["Version", `${settings.version} on Python ${settings.python}`],
        ]}
      />
      {models?.error && <p className="mt-3 text-sm text-caution">{models.error}</p>}
    </Section>
  );
}

function IndexManagement({ vectors }: { vectors: number }) {
  const all = useKnowledgeBases();
  return (
    <Section title="Index">
      <p className="mb-3 text-sm text-muted">
        {plural(vectors, "vector")} from your documents. Index again after changing chunking
        settings.
      </p>
      <Loaded query={all}>
        {(items) => (
          <ul className="divide-y divide-line/60 text-sm">
            {items.map((item) => (
              <IndexRow key={item.id} item={item} />
            ))}
          </ul>
        )}
      </Loaded>
    </Section>
  );
}

function IndexRow({ item }: { item: KnowledgeBase }) {
  const reindex = useReindexKnowledgeBase();
  return (
    <li className="py-2">
      <div className="flex items-center justify-between gap-4">
        <span className="min-w-0 wrap-anywhere">
          {item.name} <span className="text-muted">({count(item.chunk_count)})</span>
        </span>
        {reindex.data ? (
          <span role="status" className="text-muted">
            {plural(reindex.data.queued, "document")} queued
          </span>
        ) : (
          <Button
            icon={RefreshCw}
            busy={reindex.isPending}
            disabled={item.document_count === 0}
            onClick={() => reindex.mutate(item.id)}
            aria-label={`Re-index ${item.name}`}
          >
            Re-index
          </Button>
        )}
      </div>
      <ErrorNote error={reindex.error} />
    </li>
  );
}
