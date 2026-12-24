import { ArrowLeft, Download } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router";

import { download } from "../api/client";
import { useEvaluation } from "../api/hooks";
import type { EvaluationDetail, Experiment } from "../api/types";
import { ColumnChart } from "../components/charts";
import {
  Button,
  ErrorNote,
  Loaded,
  MethodName,
  Section,
  SelectField,
  Status,
} from "../components/ui";
import { count, dateTime, duration, score } from "../lib/format";
import { methodOf, metricKeys, metricName } from "./metrics";

export function RunDetails({ id }: { id: string }) {
  const run = useEvaluation(id);
  return (
    <>
      <Link
        to="/evaluation"
        className="mb-6 inline-flex items-center gap-1.5 text-sm text-muted hover:text-ink"
      >
        <ArrowLeft className="size-4" aria-hidden />
        All runs
      </Link>
      <Loaded query={run}>
        {(data) => (
          <>
            <div className="mb-8 flex flex-wrap items-start justify-between gap-4">
              <div>
                <h2 className="text-2xl font-semibold wrap-anywhere">{data.dataset_name}</h2>
                <p className="mt-1 flex flex-wrap gap-x-4 text-sm text-muted">
                  <Status status={data.status} />
                  {dateTime(data.created_at)}
                  {data.indexing_ms !== null && (
                    <span>Indexing its documents took {duration(data.indexing_ms)}</span>
                  )}
                </p>
              </div>
              {data.status === "completed" && <Downloads id={id} />}
            </div>
            {data.status === "failed" && <ErrorNote error={new Error(data.error ?? "Failed")} />}
            {(data.status === "queued" || data.status === "running") && <Progress run={data} />}
            {data.status === "completed" && <Results experiments={data.experiments} />}
          </>
        )}
      </Loaded>
    </>
  );
}

function Downloads({ id }: { id: string }) {
  const [error, setError] = useState<unknown>(null);
  const save = (format: string) => {
    setError(null);
    download(`/evaluation/results/${id}/report`, { format }).catch(setError);
  };
  return (
    <div className="flex flex-wrap gap-2">
      <Button icon={Download} onClick={() => save("markdown")}>
        Report (Markdown)
      </Button>
      <Button icon={Download} onClick={() => save("json")}>
        Data (JSON)
      </Button>
      <ErrorNote error={error} />
    </div>
  );
}

function Progress({ run }: { run: EvaluationDetail }) {
  return (
    <div className="max-w-md" role="status">
      <progress
        className="h-2 w-full overflow-hidden rounded-full [&::-moz-progress-bar]:bg-ink [&::-webkit-progress-bar]:bg-raised [&::-webkit-progress-value]:bg-ink"
        aria-label="Progress"
        value={run.done}
        max={run.total || 1}
      />
      <p className="mt-2 text-sm text-muted">
        {run.total > 0
          ? `${count(run.done)} of ${count(run.total)} questions asked`
          : "Waiting for the previous run or for the models"}
      </p>
    </div>
  );
}

function Results({ experiments }: { experiments: Experiment[] }) {
  const { ranking, answers } = metricKeys(experiments);
  const series = experiments.map((item) => ({
    key: item.name,
    name: item.name,
    method: methodOf(item),
  }));
  const rows = (keys: string[]) =>
    keys.map((key) => ({
      Metric: metricName(key),
      ...Object.fromEntries(experiments.map((item) => [item.name, item.metrics[key]])),
    }));
  // Precision depends on how many passages are relevant, so it would not compare on this scale.
  const charted = ranking.filter((key) => !key.startsWith("precision"));
  return (
    <>
      <Section title="Finding the right passages">
        <p className="mb-4 max-w-[70ch] text-sm text-muted">
          Averages over {experiments[0]?.question_count} questions whose answer is in the documents.
          1 is perfect. Recall@3 is the share of relevant passages among the first 3; MRR and NDCG
          also reward ranking them higher.
        </p>
        <ColumnChart
          title="Retrieval metrics"
          category="Metric"
          data={rows(charted)}
          series={series}
          format={(value) => value.toFixed(2)}
          domain={[0, 1]}
        />
      </Section>
      <Section title="All numbers">
        <MetricTable experiments={experiments} keys={ranking} latency />
      </Section>
      {answers.length > 0 && (
        <Section title="Answers">
          <p className="mb-4 max-w-[70ch] text-sm text-muted">
            Citation correctness and refusals are computed. Faithfulness, relevance and correctness
            are ratings by the language model, and only as good as its judgment.
          </p>
          <MetricTable experiments={experiments} keys={answers} />
        </Section>
      )}
      <Questions experiments={experiments} />
    </>
  );
}

function MetricTable({
  experiments,
  keys,
  latency = false,
}: {
  experiments: Experiment[];
  keys: string[];
  latency?: boolean;
}) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-left text-sm tabular-nums">
        <thead>
          <tr className="border-b border-line">
            <th className="py-2 pr-6 font-medium text-muted">Metric</th>
            {experiments.map((item) => (
              <th key={item.name} className="py-2 pr-6 font-medium">
                <MethodName method={methodOf(item)}>{item.name}</MethodName>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {keys.map((key) => {
            const best = Math.max(...experiments.map((item) => item.metrics[key] ?? 0));
            return (
              <tr key={key} className="border-b border-line/50">
                <th className="py-2 pr-6 font-normal text-muted">{metricName(key)}</th>
                {experiments.map((item) => {
                  const value = item.metrics[key];
                  return (
                    <td
                      key={item.name}
                      className={`py-2 pr-6 ${value === best ? "font-semibold" : ""}`}
                    >
                      {score(value)}
                    </td>
                  );
                })}
              </tr>
            );
          })}
          {latency &&
            (
              [
                ["Average time", "mean_ms"],
                ["95% within", "p95_ms"],
              ] as const
            ).map(([name, key]) => (
              <tr key={key} className="border-b border-line/50">
                <th className="py-2 pr-6 font-normal text-muted">{name}</th>
                {experiments.map((item) => (
                  <td key={item.name} className="py-2 pr-6">
                    {duration(item.latency[key])}
                  </td>
                ))}
              </tr>
            ))}
        </tbody>
      </table>
    </div>
  );
}

interface QuestionResult {
  question_id: string;
  question: string;
  answerable: boolean;
  metrics: Record<string, number>;
  answer: string | null;
}

/** Which questions a configuration got wrong is what helps to improve it. */
function Questions({ experiments }: { experiments: Experiment[] }) {
  const [name, setName] = useState(experiments.at(-1)?.name ?? "");
  const [limit, setLimit] = useState(20);
  const experiment = experiments.find((item) => item.name === name);
  const questions = (experiment?.questions ?? []) as unknown as QuestionResult[];
  const sorted = questions
    .filter((item) => item.metrics.mrr !== undefined || item.answer !== null)
    .sort((a, b) => (a.metrics.mrr ?? 2) - (b.metrics.mrr ?? 2));
  return (
    <Section
      title="Question by question"
      aside={
        <div className="w-56">
          <SelectField
            label="Configuration"
            value={name}
            onChange={setName}
            options={experiments.map((item) => ({ value: item.name, label: item.name }))}
          />
        </div>
      }
    >
      <p className="mb-3 text-sm text-muted">Hardest first.</p>
      <ul className="divide-y divide-line border-y border-line">
        {sorted.slice(0, limit).map((item) => (
          <li key={item.question_id} className="flex gap-6 py-2.5 text-sm">
            <div className="min-w-0 flex-1">
              <p className="wrap-anywhere">{item.question}</p>
              {item.answer && <p className="mt-1 text-muted wrap-anywhere">{item.answer}</p>}
            </div>
            <p className="w-40 shrink-0 text-right text-muted">{found(item)}</p>
          </li>
        ))}
      </ul>
      {sorted.length > limit && (
        <Button variant="quiet" className="mt-2" onClick={() => setLimit(limit + 50)}>
          Show more
        </Button>
      )}
    </Section>
  );
}

function found(item: QuestionResult): string {
  const { mrr } = item.metrics;
  if (!item.answerable || mrr === undefined) return "not in the documents";
  return mrr > 0 ? `first hit at rank ${Math.round(1 / mrr)}` : "not found";
}
