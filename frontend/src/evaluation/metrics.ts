import type { Experiment } from "../api/types";
import type { Method } from "../lib/lanes";

/** The method an experiment stands for, which decides its color. */
export function methodOf(experiment: Experiment): Method {
  const config = experiment.config as { rerank?: boolean; retrieval?: { mode?: Method } };
  return config.rerank ? "rerank" : (config.retrieval?.mode ?? "hybrid");
}

const NAMES: Record<string, string> = {
  mrr: "MRR",
  ndcg: "NDCG",
  precision: "Precision",
  recall: "Recall",
};

export function metricName(key: string): string {
  const [metric = "", k] = key.split("@");
  const words = metric.replaceAll("_", " ");
  const name = NAMES[metric] ?? words.charAt(0).toUpperCase() + words.slice(1);
  return k ? `${name}@${k}` : name;
}

export function metricKeys(experiments: Experiment[]) {
  const all = [...new Set(experiments.flatMap((item) => Object.keys(item.metrics)))];
  const ranking = ["recall", "precision", "ndcg", "mrr"].flatMap((metric) =>
    all.filter((key) => key.split("@")[0] === metric),
  );
  return { ranking, answers: all.filter((key) => !ranking.includes(key)) };
}
