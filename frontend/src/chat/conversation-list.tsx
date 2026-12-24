import { Trash2 } from "lucide-react";
import { useState } from "react";
import { Link, useNavigate } from "react-router";

import { useConversations, useDeleteConversation } from "../api/hooks";
import type { Conversation } from "../api/types";
import { Button, ConfirmDialog, Loaded } from "../components/ui";
import { timeAgo } from "../lib/format";

const STEP = 20;

export function ConversationList({
  knowledgeBaseId,
  currentId,
}: {
  knowledgeBaseId: string;
  currentId: string | undefined;
}) {
  const [limit, setLimit] = useState(STEP);
  const [deleting, setDeleting] = useState<Conversation | null>(null);
  const conversations = useConversations(knowledgeBaseId, limit);
  const remove = useDeleteConversation();
  const navigate = useNavigate();
  return (
    <Loaded query={conversations}>
      {({ items, total }) => (
        <>
          {items.length === 0 && (
            <p className="px-3 text-sm text-muted">Your conversations will be listed here.</p>
          )}
          <ul className="space-y-0.5">
            {items.map((item) => (
              <li key={item.id} className="group relative">
                <Link
                  to={`/chat/${item.id}`}
                  aria-current={item.id === currentId ? "page" : undefined}
                  className="block rounded-md py-2 pr-10 pl-3 text-sm hover:bg-panel aria-[current=page]:bg-panel"
                >
                  <span className="line-clamp-2 wrap-anywhere">
                    {item.title || "New conversation"}
                  </span>
                  <span className="text-xs text-muted">{timeAgo(item.updated_at)}</span>
                </Link>
                <button
                  type="button"
                  aria-label={`Delete conversation ${item.title}`}
                  onClick={() => setDeleting(item)}
                  className="absolute top-2 right-2 rounded p-1.5 text-muted opacity-0 group-hover:opacity-100 hover:text-ink focus:opacity-100 pointer-coarse:opacity-100"
                >
                  <Trash2 className="size-4" aria-hidden />
                </button>
              </li>
            ))}
          </ul>
          {total > items.length && limit < 100 && (
            <Button
              variant="quiet"
              className="mt-2 w-full"
              onClick={() => setLimit(Math.min(100, limit + STEP))}
            >
              Show older
            </Button>
          )}
          {deleting && (
            <ConfirmDialog
              title="Delete this conversation?"
              action="Delete conversation"
              busy={remove.isPending}
              error={remove.error}
              onClose={() => setDeleting(null)}
              onConfirm={() =>
                remove.mutate(deleting.id, {
                  onSuccess: () => {
                    setDeleting(null);
                    if (deleting.id === currentId) void navigate("/chat");
                  },
                })
              }
            >
              Its messages are removed. Your documents are not affected.
            </ConfirmDialog>
          )}
        </>
      )}
    </Loaded>
  );
}
