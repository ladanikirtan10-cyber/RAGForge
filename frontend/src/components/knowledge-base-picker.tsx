import type { ReactNode } from "react";
import { Link } from "react-router";

import type { KnowledgeBase } from "../api/types";
import { plural } from "../lib/format";
import type { useSelectedKnowledgeBase } from "../lib/selection";
import { Empty, Loaded, SelectField } from "./ui";

type Selection = ReturnType<typeof useSelectedKnowledgeBase>;

export function KnowledgeBasePicker({ selection }: { selection: Selection }) {
  return (
    <SelectField
      label="Knowledge base"
      value={selection.id}
      onChange={selection.select}
      options={selection.all.map((item) => ({
        value: item.id,
        label: `${item.name} (${plural(item.document_count, "document")})`,
      }))}
    />
  );
}

/** Show a page only once there is a knowledge base to use it with. */
export function NeedsKnowledgeBase({
  selection,
  children,
}: {
  selection: Selection;
  children: (selected: KnowledgeBase) => ReactNode;
}) {
  return (
    <Loaded query={selection.query}>
      {() =>
        selection.selected ? (
          children(selection.selected)
        ) : (
          <Empty title="There is no knowledge base yet">
            <Link to="/knowledge" className="text-ink underline">
              Create a knowledge base
            </Link>{" "}
            and upload documents to it first.
          </Empty>
        )
      }
    </Loaded>
  );
}
