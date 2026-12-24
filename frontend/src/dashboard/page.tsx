import { Link } from "react-router";

import { useOverview, usePerformance, useRetrievalAnalytics } from "../api/hooks";
import type { Activity, Overview } from "../api/types";
import { BarList, ColumnChart } from "../components/charts";
import {
  Empty,
  Loaded,
  MethodName,
  PageHeader,
  Section,
  Status,
  statusLabel,
} from "../components/ui";
import { count, duration, timeAgo } from "../lib/format";

const MODES = ["vector", "bm25", "hybrid"] as const;
const STAGES: Record<string, string> = {
  rewriting: "Rewrite follow-up",
  retrieval: "Search",
  reranking: "Rerank",
  context: "Build context",
  generation: "Write answer",
  checking: "Check answer",
};

export default function DashboardPage() {
  const overview = useOverview();
  return (
    <>
      <PageHeader title="Dashboard" />
      <Loaded query={overview}>
        {(data) => (
          <>
            <Totals overview={data} />
            {data.knowledge_bases === 0 ? (
              <Empty title="Start with a knowledge base">
                <Link to="/knowledge" className="text-ink underline">
                  Create a knowledge base
                </Link>
                , upload a few documents, and ask your first question. This page then shows how
                searches perform.
              </Empty>
            ) : (
              <div className="grid gap-x-12 lg:grid-cols-[3fr_2fr]">
                <div>
                  <QueriesPerDay />
                  <Stages />
                </div>
                <div>
                  <Section title="Search methods used">
                    <Usage usage={data.strategy_usage} />
                  </Section>
                  <Section title="Indexing">
                    <Indexing counts={data.documents_by_status} />
                  </Section>
                  <Section title="Recent activity">
                    <RecentActivity items={data.recent_activity} />
                  </Section>
                </div>
              </div>
            )}
          </>
        )}
      </Loaded>
    </>
  );
}

function Totals({ overview }: { overview: Overview }) {
  const figures = [
    ["Knowledge bases", count(overview.knowledge_bases)],
    ["Documents", count(overview.documents)],
    ["Chunks", count(overview.chunks)],
    ["Queries", count(overview.queries)],
    ["Average query time", duration(overview.average_latency_ms)],
  ];
  return (
    <dl className="mb-12 grid grid-cols-2 gap-x-6 gap-y-6 border-y border-line py-6 sm:grid-cols-3 lg:grid-cols-5">
      {figures.map(([label, value]) => (
        <div key={label} className="flex flex-col-reverse justify-end">
          <dt className="text-sm text-muted">{label}</dt>
          <dd className="text-3xl font-semibold">{value}</dd>
        </div>
      ))}
    </dl>
  );
}

function QueriesPerDay() {
  const retrieval = useRetrievalAnalytics();
  return (
    <Section title="Queries in the last 30 days">
      <Loaded query={retrieval}>
        {(data) =>
          data.queries_per_day.length === 0 ? (
            <Empty title="No queries yet">
              <Link to="/chat" className="text-ink underline">
                Ask a question
              </Link>{" "}
              to see activity here.
            </Empty>
          ) : (
            <ColumnChart
              title="Queries per day"
              category="Day"
              data={lastDays(data.queries_per_day)}
              series={[{ key: "queries", name: "Queries" }]}
              format={count}
            />
          )
        }
      </Loaded>
    </Section>
  );
}

/** Fill in the days without queries, so that distances on the axis are true. */
function lastDays(days: { day: string; queries: number }[]) {
  const byDay = new Map(days.map((item) => [item.day, item.queries]));
  const today = new Date();
  return Array.from({ length: 30 }, (_, index) => {
    const date = new Date(
      Date.UTC(today.getUTCFullYear(), today.getUTCMonth(), today.getUTCDate() - 29 + index),
    );
    return {
      Day: date.toLocaleDateString("en", { month: "short", day: "numeric", timeZone: "UTC" }),
      queries: byDay.get(date.toISOString().slice(0, 10)) ?? 0,
    };
  });
}

function Stages() {
  const performance = usePerformance();
  return (
    <Section title="Where the time goes">
      <Loaded query={performance}>
        {(data) => {
          const stages = Object.keys(STAGES).filter((name) => name in data.stages);
          if (stages.length === 0) return <p className="text-sm text-muted">No queries yet.</p>;
          return (
            <>
              <BarList
                format={duration}
                rows={stages.map((name) => ({
                  key: name,
                  label: STAGES[name],
                  value: data.stages[name]!,
                }))}
              />
              <p className="mt-4 max-w-[65ch] text-sm text-muted">
                Average time of each step, over the queries that needed it. Half of all queries
                finish within {duration(data.p50_latency_ms)}, 95% within{" "}
                {duration(data.p95_latency_ms)}.
                {data.average_indexing_ms !== null &&
                  ` Indexing a document takes ${duration(data.average_indexing_ms)} on average.`}
              </p>
            </>
          );
        }}
      </Loaded>
    </Section>
  );
}

function Usage({ usage }: { usage: Record<string, number> }) {
  if (Object.keys(usage).length === 0) {
    return <p className="text-sm text-muted">No queries yet.</p>;
  }
  return (
    <BarList
      format={count}
      rows={MODES.map((mode) => ({
        key: mode,
        label: <MethodName method={mode} />,
        value: usage[mode] ?? 0,
        method: mode,
      }))}
    />
  );
}

function Indexing({ counts }: { counts: Record<string, number> }) {
  const states = ["indexed", "processing", "pending", "failed"].filter((state) => counts[state]);
  if (states.length === 0) return <p className="text-sm text-muted">No documents yet.</p>;
  return (
    <ul className="space-y-2">
      {states.map((state) => (
        <li key={state} className="flex justify-between text-sm">
          <Status status={state} />
          <span className="tabular-nums">{count(counts[state]!)}</span>
        </li>
      ))}
    </ul>
  );
}

const TARGETS: Record<string, (item: Activity) => string> = {
  document: () => "/knowledge",
  query: (item) => `/explorer?query=${item.id}`,
  evaluation: (item) => `/evaluation/${item.id}`,
};

function RecentActivity({ items }: { items: Activity[] }) {
  if (items.length === 0) return <p className="text-sm text-muted">Nothing has happened yet.</p>;
  return (
    <ul className="divide-y divide-line">
      {items.map((item) => (
        <li key={item.id} className="py-2.5 text-sm">
          <Link
            to={TARGETS[item.kind]?.(item) ?? "/"}
            className="line-clamp-2 wrap-anywhere hover:underline"
          >
            {item.title}
          </Link>
          <span className="text-muted">
            {statusLabel(item.status)}, {timeAgo(item.at)}
          </span>
        </li>
      ))}
    </ul>
  );
}
