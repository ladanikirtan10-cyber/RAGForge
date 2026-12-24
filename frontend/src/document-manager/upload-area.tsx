import { useQueryClient } from "@tanstack/react-query";
import { FileUp } from "lucide-react";
import { useId, useState } from "react";

import { messageOf } from "../api/client";
import { useSettings, useUpload } from "../api/hooks";

interface Upload {
  key: number;
  name: string;
  progress: number;
  error?: string;
}

let nextKey = 0;

export function UploadArea({ knowledgeBaseId }: { knowledgeBaseId: string }) {
  const id = useId();
  const client = useQueryClient();
  const settings = useSettings();
  const upload = useUpload();
  const [uploads, setUploads] = useState<Upload[]>([]);
  const [over, setOver] = useState(false);
  const formats = settings.data?.supported_formats ?? ["pdf", "docx", "txt", "csv"];

  const change = (key: number, fields: Partial<Upload>) =>
    setUploads((all) => all.map((item) => (item.key === key ? { ...item, ...fields } : item)));

  async function send(files: File[]) {
    const batch = files.map((file) => ({ key: nextKey++, name: file.name, progress: 0 }));
    // Finished uploads have left the list by now; what remains from before are old errors.
    setUploads(batch);
    for (const [index, file] of files.entries()) {
      const { key } = batch[index]!;
      try {
        await upload.mutateAsync({
          knowledgeBaseId,
          file,
          onProgress: (progress) => change(key, { progress }),
        });
        setUploads((all) => all.filter((item) => item.key !== key));
      } catch (error) {
        change(key, { error: messageOf(error) });
      }
      for (const queryKey of [["documents"], ["knowledge-bases"], ["analytics"]]) {
        void client.invalidateQueries({ queryKey });
      }
    }
  }

  return (
    <div className="mb-8">
      <label
        htmlFor={id}
        onDragOver={(event) => {
          event.preventDefault();
          setOver(true);
        }}
        onDragLeave={() => setOver(false)}
        onDrop={(event) => {
          event.preventDefault();
          setOver(false);
          void send([...event.dataTransfer.files]);
        }}
        className={`flex cursor-pointer items-center gap-4 rounded-lg border border-dashed px-5 py-5 has-focus-visible:outline-2 has-focus-visible:outline-ink ${
          over ? "border-ink bg-raised" : "border-line hover:bg-panel"
        }`}
      >
        <FileUp className="size-6 shrink-0 text-muted" aria-hidden />
        <span>
          <span className="block font-medium">Upload documents</span>
          <span className="text-sm text-muted">
            Drop files here or click to choose.{" "}
            {formats.map((format) => format.toUpperCase()).join(", ")}
            {settings.data && `, up to ${settings.data.max_file_mb} MB each`}.
          </span>
        </span>
        <input
          id={id}
          type="file"
          multiple
          className="sr-only"
          accept={formats.map((format) => `.${format}`).join(",")}
          onChange={(event) => {
            void send([...(event.target.files ?? [])]);
            event.target.value = ""; // so that the same file can be chosen again
          }}
        />
      </label>
      {uploads.length > 0 && (
        <ul className="mt-3 space-y-2 text-sm" aria-live="polite">
          {uploads.map((item) => (
            <li key={item.key} className="wrap-anywhere">
              {item.name}:{" "}
              {item.error ? (
                <span className="text-bad">{item.error}</span>
              ) : (
                <span className="text-muted">
                  {item.progress > 0 ? `${Math.round(100 * item.progress)}% sent` : "waiting"}
                </span>
              )}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
