import { useState, type FormEvent } from "react";

import { useCreateKnowledgeBase, useUpdateKnowledgeBase } from "../api/hooks";
import type { ChunkingStrategy, KnowledgeBase } from "../api/types";
import { ChunkingFields, type ChunkingValues } from "../components/chunking-fields";
import { Button, Dialog, ErrorNote, Field, TextField } from "../components/ui";

export function KnowledgeBaseForm({
  item,
  onClose,
  onSaved,
}: {
  item?: KnowledgeBase;
  onClose: () => void;
  onSaved?: (item: KnowledgeBase) => void;
}) {
  const [name, setName] = useState(item?.name ?? "");
  const [description, setDescription] = useState(item?.description ?? "");
  const [chunking, setChunking] = useState<ChunkingValues>({
    strategy: (item?.chunking_strategy ?? "recursive") as ChunkingStrategy,
    size: item?.chunk_size ?? 800,
    overlap: item?.chunk_overlap ?? 0,
  });
  const create = useCreateKnowledgeBase();
  const update = useUpdateKnowledgeBase();
  const action = item ? "Save changes" : "Create knowledge base";

  function submit(event: FormEvent) {
    event.preventDefault();
    const body = {
      name,
      description,
      chunking_strategy: chunking.strategy,
      chunk_size: chunking.size,
      chunk_overlap: chunking.overlap,
    };
    const onSuccess = (saved: KnowledgeBase) => {
      onSaved?.(saved);
      onClose();
    };
    if (item) update.mutate({ id: item.id, ...body }, { onSuccess });
    else create.mutate(body, { onSuccess });
  }

  return (
    <Dialog title={item ? "Edit knowledge base" : "New knowledge base"} onClose={onClose}>
      <form onSubmit={submit} className="space-y-4">
        <TextField
          label="Name"
          required
          maxLength={120}
          value={name}
          onChange={(event) => setName(event.target.value)}
        />
        <Field label="Description (optional)">
          {(id) => (
            <textarea
              id={id}
              className="field"
              rows={2}
              maxLength={2000}
              value={description}
              onChange={(event) => setDescription(event.target.value)}
            />
          )}
        </Field>
        <ChunkingFields value={chunking} onChange={setChunking} />
        {item && item.document_count > 0 && (
          <p className="text-sm text-muted">
            New chunking settings apply to documents indexed from now on. Use “Re-index all” to
            apply them to the existing ones.
          </p>
        )}
        <ErrorNote error={create.error ?? update.error} />
        <div className="flex justify-end gap-2">
          <Button onClick={onClose}>Cancel</Button>
          <Button type="submit" variant="primary" busy={create.isPending || update.isPending}>
            {action}
          </Button>
        </div>
      </form>
    </Dialog>
  );
}
