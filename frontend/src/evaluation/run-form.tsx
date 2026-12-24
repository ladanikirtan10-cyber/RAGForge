import { FlaskConical } from "lucide-react";
import { useState, type FormEvent } from "react";
import { useNavigate } from "react-router";

import { useDatasets, useRunEvaluation } from "../api/hooks";
import { KnowledgeBasePicker, NeedsKnowledgeBase } from "../components/knowledge-base-picker";
import { Button, Checkbox, ErrorNote, Field, SelectField } from "../components/ui";
import { plural } from "../lib/format";
import { useSelectedKnowledgeBase } from "../lib/selection";

const OWN = "own-file";

export function RunForm() {
  const selection = useSelectedKnowledgeBase();
  const datasets = useDatasets();
  const run = useRunEvaluation();
  const navigate = useNavigate();
  const [name, setName] = useState("");
  const [file, setFile] = useState<{ name: string; data: Record<string, unknown> } | null>(null);
  const [fileError, setFileError] = useState<unknown>(null);
  const [answers, setAnswers] = useState(false);
  const [judge, setJudge] = useState(false);
  const chosen = name || (datasets.data?.[0]?.name ?? OWN);

  async function read(selected: File | undefined) {
    setFile(null);
    setFileError(null);
    if (!selected) return;
    try {
      const data: unknown = JSON.parse(await selected.text());
      if (typeof data !== "object" || data === null || Array.isArray(data)) throw new Error();
      setFile({ name: selected.name, data: data as Record<string, unknown> });
    } catch {
      setFileError(new Error(`${selected.name} is not a JSON object.`));
    }
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    run.mutate(
      {
        knowledge_base_id: selection.id,
        dataset: chosen === OWN ? file!.data : chosen,
        k_values: [1, 3, 5],
        answers,
        judge: answers && judge,
      },
      { onSuccess: (created) => void navigate(`/evaluation/${created.id}`) },
    );
  }

  return (
    <NeedsKnowledgeBase selection={selection}>
      {() => (
        <form onSubmit={submit} className="space-y-5">
          <h2 className="text-lg font-semibold">New run</h2>
          <KnowledgeBasePicker selection={selection} />
          <SelectField
            label="Dataset"
            value={chosen}
            onChange={setName}
            options={[
              ...(datasets.data ?? []).map((item) => ({
                value: item.name,
                label: `${item.name} (${plural(item.questions, "question")})`,
              })),
              { value: OWN, label: "Your own file" },
            ]}
            hint={
              chosen === "northwind"
                ? "Asks about the sample documents. Upload those from the samples folder first."
                : undefined
            }
          />
          {chosen === OWN && (
            <Field
              label="Dataset file (JSON)"
              hint="Questions with their relevant documents and supporting text. The format is described in docs/EVALUATION.md."
            >
              {(id) => (
                <input
                  id={id}
                  type="file"
                  required
                  accept=".json,application/json"
                  className="field text-sm file:mr-3 file:rounded file:border-0 file:bg-raised file:px-2 file:py-1 file:text-ink"
                  onChange={(event) => void read(event.target.files?.[0])}
                />
              )}
            </Field>
          )}
          <div>
            <Checkbox label="Also write answers (slow)" checked={answers} onChange={setAnswers} />
            <Checkbox
              label="Let the language model rate them"
              checked={answers && judge}
              disabled={!answers}
              onChange={setJudge}
            />
          </div>
          <ErrorNote error={fileError ?? run.error} />
          <Button
            type="submit"
            variant="primary"
            icon={FlaskConical}
            busy={run.isPending}
            disabled={chosen === OWN && !file}
          >
            Run evaluation
          </Button>
        </form>
      )}
    </NeedsKnowledgeBase>
  );
}
