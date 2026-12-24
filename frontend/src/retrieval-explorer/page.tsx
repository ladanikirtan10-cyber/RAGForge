import { useMutation } from "@tanstack/react-query";
import { Search } from "lucide-react";
import { useState, type FormEvent } from "react";
import { useSearchParams } from "react-router";

import { search, usePreferences, useRetrieval } from "../api/hooks";
import type { Mode } from "../api/types";
import { KnowledgeBasePicker, NeedsKnowledgeBase } from "../components/knowledge-base-picker";
import {
  Button,
  Checkbox,
  Choices,
  ErrorNote,
  Loaded,
  Loading,
  MethodName,
  NumberField,
  PageHeader,
  TextField,
} from "../components/ui";
import { useSelectedKnowledgeBase } from "../lib/selection";
import { Comparison } from "./comparison";
import { RetrievalResult } from "./result";

const MODES: Mode[] = ["vector", "bm25", "hybrid"];

export default function ExplorerPage() {
  const [params] = useSearchParams();
  const queryId = params.get("query");
  return (
    <>
      <PageHeader title="Retrieval explorer">
        Search without writing an answer, and follow each passage from its first rank to its last.
      </PageHeader>
      {queryId ? <PastQuery id={queryId} /> : <NewSearch />}
    </>
  );
}

function PastQuery({ id }: { id: string }) {
  const retrieval = useRetrieval(id);
  const [, setParams] = useSearchParams();
  return (
    <Loaded query={retrieval}>
      {(data) => (
        <>
          <div className="mb-6 flex flex-wrap items-start justify-between gap-4">
            <h2 className="max-w-[60ch] text-xl font-semibold wrap-anywhere">{data.question}</h2>
            <Button onClick={() => setParams({})}>New search</Button>
          </div>
          <RetrievalResult retrieval={data} />
        </>
      )}
    </Loaded>
  );
}

function NewSearch() {
  const selection = useSelectedKnowledgeBase();
  const preferences = usePreferences();
  return (
    <NeedsKnowledgeBase selection={selection}>
      {() => (
        <Loaded query={preferences}>
          {(defaults) => <SearchForm selection={selection} defaults={defaults} />}
        </Loaded>
      )}
    </NeedsKnowledgeBase>
  );
}

function SearchForm({
  selection,
  defaults,
}: {
  selection: ReturnType<typeof useSelectedKnowledgeBase>;
  defaults: { mode: Mode; top_k: number; rerank: boolean };
}) {
  const [question, setQuestion] = useState("");
  const [mode, setMode] = useState<Mode | "all">(defaults.mode);
  const [topK, setTopK] = useState(defaults.top_k);
  const [rerank, setRerank] = useState(defaults.rerank);
  const run = useMutation({
    mutationFn: () =>
      Promise.all(
        (mode === "all" ? MODES : [mode]).map((item) =>
          search({
            knowledge_base_id: selection.id,
            question,
            mode: item,
            top_k: topK,
            // Reranking would give all three nearly the same order and hide how they differ.
            rerank: mode !== "all" && rerank,
          }),
        ),
      ),
  });

  function submit(event: FormEvent) {
    event.preventDefault();
    run.mutate();
  }

  return (
    <>
      <form onSubmit={submit} className="mb-10 space-y-4 rounded-lg bg-panel p-5">
        <div className="grid gap-4 md:grid-cols-[1fr_16rem]">
          <TextField
            label="Question"
            required
            pattern=".*\S.*"
            maxLength={2000}
            placeholder="What would you ask your documents?"
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
          />
          <KnowledgeBasePicker selection={selection} />
        </div>
        <div className="flex flex-wrap items-end gap-x-6 gap-y-4">
          <Choices
            label="Search method"
            value={mode}
            onChange={setMode}
            options={[
              ...MODES.map((item) => ({ value: item, label: <MethodName method={item} /> })),
              { value: "all", label: "Compare all" },
            ]}
          />
          <div className="w-24">
            <NumberField label="Results" min={1} max={50} value={topK} onChange={setTopK} />
          </div>
          <Checkbox
            label="Rerank"
            checked={mode !== "all" && rerank}
            disabled={mode === "all"}
            onChange={setRerank}
          />
          <Button
            type="submit"
            variant="primary"
            icon={Search}
            busy={run.isPending}
            className="ml-auto"
          >
            Search
          </Button>
        </div>
      </form>
      {run.isPending ? (
        <Loading label="Searching" />
      ) : run.error ? (
        <ErrorNote error={run.error} />
      ) : run.data && run.data.length > 1 ? (
        <Comparison results={run.data} />
      ) : (
        run.data?.[0] && <RetrievalResult key={run.data[0].query_id} retrieval={run.data[0]} />
      )}
    </>
  );
}
