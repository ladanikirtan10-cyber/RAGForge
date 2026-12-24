import { useParams } from "react-router";

import { PageHeader } from "../components/ui";
import { RunDetails } from "./run-details";
import { RunForm } from "./run-form";
import { RunList } from "./run-list";

export default function EvaluationPage() {
  const { runId } = useParams();
  return (
    <>
      <PageHeader title="Evaluation studio">
        Measure how well vector search, BM25, hybrid search and reranking find the right passages
        for questions with known answers.
      </PageHeader>
      {runId ? (
        <RunDetails id={runId} />
      ) : (
        <div className="grid gap-12 lg:grid-cols-[20rem_1fr]">
          <RunForm />
          <RunList />
        </div>
      )}
    </>
  );
}
