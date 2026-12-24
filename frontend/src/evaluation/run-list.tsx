import { useState } from "react";
import { Link } from "react-router";

import { useEvaluations, useKnowledgeBases } from "../api/hooks";
import { Empty, Loaded, Pager, Section, Status } from "../components/ui";
import { dateTime } from "../lib/format";

export function RunList() {
  const [offset, setOffset] = useState(0);
  const runs = useEvaluations(offset, 10);
  const names = new Map(useKnowledgeBases().data?.map((item) => [item.id, item.name]));
  return (
    <Section title="Runs">
      <Loaded query={runs}>
        {(page) =>
          page.items.length === 0 ? (
            <Empty title="No runs yet">
              A run asks every question of a dataset four times, once with each configuration, and
              compares what was found with what should have been.
            </Empty>
          ) : (
            <>
              <ul className="divide-y divide-line border-y border-line">
                {page.items.map((run) => (
                  <li key={run.id} className="flex flex-wrap items-center gap-x-6 gap-y-1 py-3">
                    <Link
                      to={`/evaluation/${run.id}`}
                      className="min-w-0 flex-1 basis-48 hover:underline"
                    >
                      <span className="block font-medium wrap-anywhere">{run.dataset_name}</span>
                      <span className="text-sm text-muted">
                        {names.get(run.knowledge_base_id)}, {dateTime(run.created_at)}
                      </span>
                    </Link>
                    <Status status={run.status} />
                  </li>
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
