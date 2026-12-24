import { ChevronDown, RefreshCw, Trash2 } from "lucide-react";
import { useDeferredValue, useEffect, useRef, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";

import {
  isBusy,
  useDeleteDocument,
  useDocumentChunks,
  useDocuments,
  useReindexDocument,
} from "../api/hooks";
import type { Document } from "../api/types";
import { EvidenceText } from "../components/passages";
import {
  Button,
  ConfirmDialog,
  Empty,
  ErrorNote,
  Loaded,
  Pager,
  Section,
  Status,
} from "../components/ui";
import { count, dateTime, duration, fileSize, pages, plural, STRATEGY_NAMES } from "../lib/format";

const LIMIT = 20;

export function DocumentList({ knowledgeBaseId }: { knowledgeBaseId: string }) {
  const [text, setText] = useState("");
  const [offset, setOffset] = useState(0);
  const search = useDeferredValue(text.trim());
  const documents = useDocuments({
    knowledge_base_id: knowledgeBaseId,
    search: search || undefined,
    limit: LIMIT,
    offset,
  });
  useRefreshWhenIndexed(documents.data?.items);
  return (
    <Section
      title="Documents"
      aside={
        <input
          type="search"
          aria-label="Search documents by name"
          placeholder="Search by name"
          className="field max-w-56"
          value={text}
          onChange={(event) => {
            setText(event.target.value);
            setOffset(0);
          }}
        />
      }
    >
      <Loaded query={documents}>
        {(page) =>
          page.items.length === 0 ? (
            <Empty title={search ? "No document has this name" : "No documents yet"}>
              {search ? "Try a shorter part of the name." : "Upload files above to fill the index."}
            </Empty>
          ) : (
            <>
              <ul className="divide-y divide-line border-y border-line">
                {page.items.map((document) => (
                  <DocumentRow key={document.id} document={document} />
                ))}
              </ul>
              <Pager page={page} onChange={setOffset} />
            </>
          )
        }
      </Loaded>
    </Section>
  );
}

/** Chunk counts shown elsewhere change once a document is done. */
function useRefreshWhenIndexed(documents: Document[] | undefined) {
  const client = useQueryClient();
  const busy = documents?.filter(isBusy).length ?? 0;
  const before = useRef(busy);
  useEffect(() => {
    if (busy < before.current) {
      void client.invalidateQueries({ queryKey: ["knowledge-bases"] });
      void client.invalidateQueries({ queryKey: ["analytics"] });
    }
    before.current = busy;
  }, [busy, client]);
}

function DocumentRow({ document }: { document: Document }) {
  const [open, setOpen] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const reindex = useReindexDocument();
  const remove = useDeleteDocument();
  return (
    <li className="py-3">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
        <button
          type="button"
          aria-expanded={open}
          onClick={() => setOpen(!open)}
          className="flex min-w-0 flex-1 basis-64 items-start gap-2 text-left"
        >
          <ChevronDown
            className={`mt-1 size-4 shrink-0 text-muted transition-transform ${open ? "" : "-rotate-90"}`}
            aria-hidden
          />
          <span className="min-w-0">
            <span className="block wrap-anywhere">{document.filename}</span>
            <span className="text-sm text-muted">
              {fileSize(document.size_bytes)}
              {document.page_count !== null && `, ${plural(document.page_count, "page")}`}
              {document.status === "indexed" && `, ${plural(document.chunk_count, "chunk")}`}
            </span>
          </span>
        </button>
        <span className="w-28">
          <Status status={document.status} />
        </span>
        <span className="flex">
          <Button
            variant="quiet"
            icon={RefreshCw}
            disabled={isBusy(document)}
            busy={reindex.isPending}
            aria-label={`Re-index ${document.filename}`}
            title="Re-index"
            onClick={() => reindex.mutate(document.id)}
          />
          <Button
            variant="quiet"
            icon={Trash2}
            aria-label={`Delete ${document.filename}`}
            title="Delete"
            onClick={() => setDeleting(true)}
          />
        </span>
      </div>
      {document.error_message && (
        <p className="mt-1 pl-6 text-sm text-bad">{document.error_message}</p>
      )}
      <ErrorNote error={reindex.error} />
      {open && <DocumentDetails document={document} />}
      {deleting && (
        <ConfirmDialog
          title={`Delete ${document.filename}?`}
          action="Delete document"
          busy={remove.isPending}
          error={remove.error}
          onClose={() => setDeleting(false)}
          onConfirm={() => remove.mutate(document.id)}
        >
          Its file and chunks are removed. Past answers keep their text but lose the quoted
          evidence.
        </ConfirmDialog>
      )}
    </li>
  );
}

function DocumentDetails({ document }: { document: Document }) {
  const details = document.details as { title?: string; author?: string; created_at?: string };
  const chunking = document.chunking as {
    strategy: keyof typeof STRATEGY_NAMES;
    chunk_size: number;
    overlap: number;
  } | null;
  const facts: [string, string | null | undefined][] = [
    ["Title", details.title],
    ["Author", details.author],
    ["Written", details.created_at && dateTime(details.created_at)],
    ["Uploaded", dateTime(document.created_at)],
    ["Indexed", document.indexed_at && dateTime(document.indexed_at)],
    ["Indexing time", document.indexing_ms !== null ? duration(document.indexing_ms) : null],
    ["Words", document.word_count !== null ? count(document.word_count) : null],
    [
      "Chunking",
      chunking &&
        `${STRATEGY_NAMES[chunking.strategy]}, ${chunking.chunk_size} characters` +
          (chunking.overlap ? `, ${chunking.overlap} overlap` : ""),
    ],
    ["Embedding model", document.embedding_model],
    ["Index version", document.index_version ? String(document.index_version) : null],
    ["SHA-256", document.sha256],
  ];
  return (
    <div className="mt-4 ml-6 space-y-5">
      <dl className="grid gap-x-8 gap-y-3 text-sm sm:grid-cols-2">
        {facts.map(
          ([label, value]) =>
            value && (
              <div key={label}>
                <dt className="text-muted">{label}</dt>
                <dd className="wrap-anywhere">{value}</dd>
              </div>
            ),
        )}
      </dl>
      {document.warnings.length > 0 && (
        <ul className="list-disc pl-5 text-sm text-caution">
          {document.warnings.map((warning) => (
            <li key={warning}>{warning}</li>
          ))}
        </ul>
      )}
      {document.truncated_chunks > 0 && (
        <p className="text-sm text-caution">
          {plural(document.truncated_chunks, "chunk")} exceed what the embedding model reads. Vector
          search ignores their ends. A smaller chunk size avoids this.
        </p>
      )}
      {document.status === "indexed" && <Chunks id={document.id} />}
    </div>
  );
}

function Chunks({ id }: { id: string }) {
  const [offset, setOffset] = useState(0);
  const chunks = useDocumentChunks(id, offset, 5);
  return (
    <Loaded query={chunks}>
      {(page) => (
        <div>
          <h3 className="mb-2 text-sm font-semibold">Chunks</h3>
          <ol className="space-y-3">
            {page.items.map((chunk) => (
              <li key={chunk.id} className="border-l-2 border-line pl-4">
                <p className="mb-1 text-xs text-muted">
                  Chunk {chunk.chunk_index + 1}, characters {count(chunk.char_start)}–
                  {count(chunk.char_end)}
                  {chunk.page_start !== null && `, ${pages(chunk.page_start, chunk.page_end)}`}
                </p>
                <EvidenceText text={chunk.text} />
              </li>
            ))}
          </ol>
          <Pager page={page} onChange={setOffset} />
        </div>
      )}
    </Loaded>
  );
}
