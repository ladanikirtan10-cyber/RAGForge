import { Pencil, Plus, RefreshCw, Trash2 } from "lucide-react";
import { useState } from "react";

import {
  useDeleteKnowledgeBase,
  useKnowledgeBases,
  useReindexKnowledgeBase,
} from "../api/hooks";
import type { KnowledgeBase } from "../api/types";
import {
  Button,
  ConfirmDialog,
  Empty,
  ErrorNote,
  Loaded,
  PageHeader,
} from "../components/ui";
import { plural, STRATEGY_NAMES } from "../lib/format";
import { useSelectedKnowledgeBase } from "../lib/selection";
import { DocumentList } from "./document-list";
import { KnowledgeBaseForm } from "./knowledge-base-form";
import { UploadArea } from "./upload-area";

export default function KnowledgePage() {
  const query = useKnowledgeBases();
  const { selected, select } = useSelectedKnowledgeBase();
  const [creating, setCreating] = useState(false);
  return (
    <>
      <PageHeader title="Knowledge bases">
        A knowledge base is a set of documents that are searched together. Each has its own index.
      </PageHeader>
      <Loaded query={query}>
        {(all) => (
          <div className="grid gap-8 lg:grid-cols-[14rem_1fr]">
            <div>
              <Button
                variant={all.length ? "secondary" : "primary"}
                icon={Plus}
                className="mb-3 w-full"
                onClick={() => setCreating(true)}
              >
                New knowledge base
              </Button>
              <ul className="space-y-1">
                {all.map((item) => (
                  <li key={item.id}>
                    <button
                      type="button"
                      aria-current={item.id === selected?.id}
                      onClick={() => select(item.id)}
                      className="w-full rounded-md px-3 py-2 text-left hover:bg-panel aria-[current=true]:bg-panel"
                    >
                      <span className="block wrap-anywhere">{item.name}</span>
                      <span className="text-sm text-muted">
                        {plural(item.document_count, "document")}
                      </span>
                    </button>
                  </li>
                ))}
              </ul>
            </div>
            {selected ? (
              <Details key={selected.id} item={selected} />
            ) : (
              <Empty title="Create your first knowledge base">
                Give it a name, then upload PDF, DOCX, TXT or CSV files to search.
              </Empty>
            )}
          </div>
        )}
      </Loaded>
      {creating && (
        <KnowledgeBaseForm onClose={() => setCreating(false)} onSaved={(item) => select(item.id)} />
      )}
    </>
  );
}

function Details({ item }: { item: KnowledgeBase }) {
  const [open, setOpen] = useState<"edit" | "delete" | null>(null);
  const reindex = useReindexKnowledgeBase();
  const remove = useDeleteKnowledgeBase();
  return (
    <div className="min-w-0">
      <div className="mb-6 flex flex-wrap items-start justify-between gap-4">
        <div className="min-w-0">
          <h2 className="text-2xl font-semibold wrap-anywhere">{item.name}</h2>
          {item.description && (
            <p className="mt-1 max-w-[65ch] text-muted">{item.description}</p>
          )}
          <p className="mt-1 text-sm text-muted">
            {plural(item.chunk_count, "chunk")}. {STRATEGY_NAMES[item.chunking_strategy]} chunking
            with up to {item.chunk_size} characters
            {item.chunk_overlap > 0 && ` and ${item.chunk_overlap} overlap`}.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <Button icon={Pencil} onClick={() => setOpen("edit")}>
            Edit
          </Button>
          <Button
            icon={RefreshCw}
            busy={reindex.isPending}
            disabled={item.document_count === 0}
            onClick={() => reindex.mutate(item.id)}
          >
            Re-index all
          </Button>
          <Button icon={Trash2} onClick={() => setOpen("delete")}>
            Delete
          </Button>
        </div>
      </div>
      <ErrorNote error={reindex.error} />
      <UploadArea knowledgeBaseId={item.id} />
      <DocumentList knowledgeBaseId={item.id} />
      {open === "edit" && <KnowledgeBaseForm item={item} onClose={() => setOpen(null)} />}
      {open === "delete" && (
        <ConfirmDialog
          title={`Delete ${item.name}?`}
          action="Delete knowledge base"
          busy={remove.isPending}
          error={remove.error}
          onClose={() => setOpen(null)}
          onConfirm={() => remove.mutate(item.id)}
        >
          Its {plural(item.document_count, "document")}, conversations, query history and
          evaluations are deleted too. This cannot be undone.
        </ConfirmDialog>
      )}
    </div>
  );
}
