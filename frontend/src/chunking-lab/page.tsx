import { useMutation } from "@tanstack/react-query";
import { Scissors } from "lucide-react";
import { useState, type FormEvent } from "react";

import { previewChunks, useDocuments } from "../api/hooks";
import type { ChunkingPreview, ChunkingStrategy } from "../api/types";
import {
  ChunkingFields,
  overlapFor,
  STRATEGIES,
  type ChunkingValues,
} from "../components/chunking-fields";
import {
  Button,
  Choices,
  ErrorNote,
  Field,
  Loading,
  PageHeader,
  SelectField,
} from "../components/ui";
import { ChunkView } from "./chunk-view";
import { MethodTable } from "./method-table";

const EXAMPLE = `The NR-7 robotic arm lifts up to 7 kg. Its joints need lubrication every 500 operating hours. Use only the lubricant supplied by the manufacturer.

Before any maintenance, disconnect the arm from the power supply and wait two minutes. Capacitors in the controller stay charged for a short time.

Employees receive 28 days of paid vacation per year. Unused days expire at the end of March. Requests go to the team lead at least two weeks ahead.`;

export interface MethodResult {
  strategy: ChunkingStrategy;
  preview: ChunkingPreview;
}

export default function ChunkingPage() {
  const [source, setSource] = useState<"text" | "document">("text");
  const [text, setText] = useState(EXAMPLE);
  const [documentId, setDocumentId] = useState("");
  const [values, setValues] = useState<ChunkingValues>({
    strategy: "recursive",
    size: 200,
    overlap: 0,
  });
  const [shown, setShown] = useState<ChunkingStrategy>("recursive");
  const documents = useDocuments({ status: "indexed", limit: 100 });
  const choices = documents.data?.items ?? [];
  const chosen = documentId || choices[0]?.id;

  const run = useMutation({
    mutationFn: (strategies: ChunkingStrategy[]) =>
      Promise.all(
        strategies.map(async (strategy): Promise<MethodResult> => {
          const overlap = overlapFor(strategy, values);
          const input = source === "text" ? { text } : { document_id: chosen };
          const body = { ...input, strategy, chunk_size: values.size, overlap };
          return { strategy, preview: await previewChunks(body) };
        }),
      ),
    onSuccess: (results) =>
      setShown(results.length > 1 ? values.strategy : results[0]!.strategy),
  });
  const current = run.data?.find((result) => result.strategy === shown);

  function submit(event: FormEvent) {
    event.preventDefault();
    const { submitter } = event.nativeEvent as SubmitEvent;
    const all = (submitter as HTMLButtonElement | null)?.value === "all";
    run.mutate(all ? STRATEGIES : [values.strategy]);
  }

  return (
    <>
      <PageHeader title="Chunking lab">
        See where each method would cut a text before you index anything with it.
      </PageHeader>
      <div className="grid gap-10 lg:grid-cols-[19rem_1fr]">
        <form onSubmit={submit} className="space-y-5">
          <Choices
            label="Source"
            value={source}
            onChange={setSource}
            options={[
              { value: "text", label: "Pasted text" },
              { value: "document", label: "Document" },
            ]}
          />
          {source === "text" ? (
            <Field label="Text">
              {(id) => (
                <textarea
                  id={id}
                  required
                  rows={9}
                  maxLength={100_000}
                  className="field evidence text-sm"
                  value={text}
                  onChange={(event) => setText(event.target.value)}
                />
              )}
            </Field>
          ) : choices.length > 0 ? (
            <SelectField
              label="Document"
              value={chosen}
              onChange={setDocumentId}
              options={choices.map((item) => ({ value: item.id, label: item.filename }))}
            />
          ) : (
            <p className="text-sm text-muted">
              {documents.isPending ? "Loading documents" : "There is no indexed document yet."}
            </p>
          )}
          <ChunkingFields value={values} onChange={setValues} />
          <div className="flex flex-wrap gap-2">
            <Button
              type="submit"
              value="one"
              variant="primary"
              icon={Scissors}
              busy={run.isPending}
              disabled={source === "document" && !chosen}
            >
              Cut text
            </Button>
            <Button
              type="submit"
              value="all"
              disabled={run.isPending || (source === "document" && !chosen)}
            >
              Compare all methods
            </Button>
          </div>
        </form>
        <div className="min-w-0">
          {run.isPending ? (
            <Loading label="Cutting the text" />
          ) : run.error ? (
            <ErrorNote error={run.error} />
          ) : run.data && current ? (
            <>
              <MethodTable results={run.data} shown={shown} onShow={setShown} />
              <ChunkView key={shown} preview={current.preview} />
            </>
          ) : (
            <p className="max-w-[55ch] text-muted">
              Choose a method and cut the text. The result shows every boundary, the text two
              chunks share, and chunks too long for the embedding model.
            </p>
          )}
        </div>
      </div>
    </>
  );
}
