import {
  CircleAlert,
  CircleCheck,
  CircleDashed,
  LoaderCircle,
  TriangleAlert,
  type LucideIcon,
} from "lucide-react";
import {
  useEffect,
  useId,
  useRef,
  type ButtonHTMLAttributes,
  type InputHTMLAttributes,
  type ReactNode,
  type SelectHTMLAttributes,
} from "react";

import { messageOf } from "../api/client";
import { MODE_NAMES } from "../lib/format";
import type { Method } from "../lib/lanes";

const BUTTONS = {
  primary: "bg-ink text-ground font-semibold hover:bg-white",
  secondary: "border border-line text-ink hover:bg-raised",
  quiet: "text-muted hover:bg-raised hover:text-ink",
  danger: "bg-bad text-ground font-semibold hover:brightness-110",
};

export function Button({
  variant = "secondary",
  busy = false,
  icon: Icon,
  children,
  className = "",
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: keyof typeof BUTTONS;
  busy?: boolean;
  icon?: LucideIcon;
}) {
  return (
    <button
      type="button"
      {...props}
      disabled={props.disabled || busy}
      className={`inline-flex min-h-9 items-center justify-center gap-2 rounded-md px-3 py-1.5 text-sm transition-colors disabled:cursor-not-allowed disabled:opacity-50 ${BUTTONS[variant]} ${className}`}
    >
      {busy ? (
        <LoaderCircle className="size-4 animate-spin" aria-hidden />
      ) : (
        Icon && <Icon className="size-4 shrink-0" aria-hidden />
      )}
      {children}
    </button>
  );
}

export function PageHeader({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <header className="mb-8 max-w-[70ch]">
      <h1 className="text-3xl font-semibold">{title}</h1>
      {children && <p className="mt-2 text-muted">{children}</p>}
    </header>
  );
}

export function Section({
  title,
  aside,
  children,
}: {
  title: string;
  aside?: ReactNode;
  children: ReactNode;
}) {
  const id = useId();
  return (
    <section aria-labelledby={id} className="mb-10">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <h2 id={id} className="text-lg font-semibold">
          {title}
        </h2>
        {aside}
      </div>
      {children}
    </section>
  );
}

export function Field({
  label,
  hint,
  children,
}: {
  label: string;
  hint?: string;
  children: (id: string) => ReactNode;
}) {
  const id = useId();
  return (
    <div>
      <label htmlFor={id} className="mb-1 block text-sm font-medium">
        {label}
      </label>
      {children(id)}
      {hint && <p className="mt-1 text-xs text-muted">{hint}</p>}
    </div>
  );
}

export function TextField({
  label,
  hint,
  className = "",
  ...props
}: InputHTMLAttributes<HTMLInputElement> & { label: string; hint?: string }) {
  return (
    <Field label={label} hint={hint}>
      {(id) => <input id={id} {...props} className={`field ${className}`} />}
    </Field>
  );
}

export function NumberField({
  value,
  onChange,
  ...props
}: Omit<InputHTMLAttributes<HTMLInputElement>, "value" | "onChange"> & {
  label: string;
  hint?: string;
  value: number;
  onChange: (value: number) => void;
}) {
  return (
    <TextField
      type="number"
      required
      {...props}
      // While the field is empty the value is NaN, and "required" stops the form.
      value={Number.isNaN(value) ? "" : value}
      onChange={(event) => onChange(event.target.valueAsNumber)}
    />
  );
}

export function SelectField({
  label,
  hint,
  options,
  onChange,
  ...props
}: Omit<SelectHTMLAttributes<HTMLSelectElement>, "onChange"> & {
  label: string;
  hint?: string;
  options: { value: string; label: string }[];
  onChange: (value: string) => void;
}) {
  return (
    <Field label={label} hint={hint}>
      {(id) => (
        <select
          id={id}
          {...props}
          className="field"
          onChange={(event) => onChange(event.target.value)}
        >
          {options.map((option) => (
            <option key={option.value} value={option.value}>
              {option.label}
            </option>
          ))}
        </select>
      )}
    </Field>
  );
}

export function Checkbox({
  label,
  checked,
  onChange,
  disabled,
}: {
  label: string;
  checked: boolean;
  onChange: (checked: boolean) => void;
  disabled?: boolean;
}) {
  return (
    <label className="flex min-h-9 items-center gap-2 text-sm has-disabled:opacity-50">
      <input
        type="checkbox"
        className="size-4 accent-ink"
        checked={checked}
        disabled={disabled}
        onChange={(event) => onChange(event.target.checked)}
      />
      {label}
    </label>
  );
}

/** A row of choices of which one is active. */
export function Choices<Value extends string>({
  label,
  value,
  options,
  onChange,
}: {
  label: string;
  value: Value;
  options: { value: Value; label: ReactNode }[];
  onChange: (value: Value) => void;
}) {
  const name = useId();
  return (
    <fieldset>
      <legend className="mb-1 text-sm font-medium">{label}</legend>
      <div className="inline-flex flex-wrap rounded-md border border-line bg-ground p-0.5">
        {options.map((option) => (
          <label
            key={option.value}
            className="flex min-h-8 cursor-pointer items-center gap-2 rounded px-3 text-sm text-muted has-checked:bg-raised has-checked:text-ink has-focus-visible:outline-2 has-focus-visible:outline-ink"
          >
            <input
              type="radio"
              className="sr-only"
              name={name}
              value={option.value}
              checked={option.value === value}
              onChange={() => onChange(option.value)}
            />
            {option.label}
          </label>
        ))}
      </div>
    </fieldset>
  );
}

const METHOD_COLORS: Record<Method, string> = {
  vector: "bg-vector",
  bm25: "bg-bm25",
  hybrid: "bg-hybrid",
  rerank: "bg-rerank",
};

export const METHOD_NAMES: Record<Method, string> = { ...MODE_NAMES, rerank: "Reranked" };

/** The name of a retrieval method with its color. */
export function MethodName({ method, children }: { method: Method; children?: ReactNode }) {
  return (
    <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
      <span className={`size-2.5 rounded-full ${METHOD_COLORS[method]}`} aria-hidden />
      {children ?? METHOD_NAMES[method]}
    </span>
  );
}

const STATUS: Record<string, { label: string; icon: LucideIcon; tone: string }> = {
  pending: { label: "Waiting", icon: CircleDashed, tone: "text-muted" },
  queued: { label: "Waiting", icon: CircleDashed, tone: "text-muted" },
  processing: { label: "Indexing", icon: LoaderCircle, tone: "text-ink" },
  running: { label: "Running", icon: LoaderCircle, tone: "text-ink" },
  indexed: { label: "Indexed", icon: CircleCheck, tone: "text-good" },
  completed: { label: "Completed", icon: CircleCheck, tone: "text-good" },
  answered: { label: "Answered", icon: CircleCheck, tone: "text-good" },
  search_only: { label: "Searched", icon: CircleCheck, tone: "text-muted" },
  unverified: { label: "Not verified", icon: TriangleAlert, tone: "text-caution" },
  insufficient_evidence: { label: "Not in documents", icon: CircleDashed, tone: "text-muted" },
  failed: { label: "Failed", icon: CircleAlert, tone: "text-bad" },
};

export const statusLabel = (status: string) => STATUS[status]?.label ?? status;

export function Status({ status }: { status: string }) {
  const { label, icon: Icon, tone } = STATUS[status] ?? STATUS.pending!;
  const spins = Icon === LoaderCircle;
  return (
    <span className="inline-flex items-center gap-1.5 text-sm whitespace-nowrap">
      <Icon className={`size-4 ${tone} ${spins ? "animate-spin" : ""}`} aria-hidden />
      {label}
    </span>
  );
}

export function Loading({ label = "Loading" }: { label?: string }) {
  return (
    <p role="status" className="flex items-center gap-2 py-6 text-sm text-muted">
      <LoaderCircle className="size-4 animate-spin" aria-hidden />
      {label}
    </p>
  );
}

export function ErrorNote({ error, onRetry }: { error: unknown; onRetry?: () => void }) {
  if (!error) return null;
  return (
    <div
      role="alert"
      className="flex flex-wrap items-center gap-3 rounded-md border border-bad/50 bg-bad/10 px-3 py-2 text-sm"
    >
      <CircleAlert className="size-4 shrink-0 text-bad" aria-hidden />
      <span className="min-w-0 flex-1 wrap-anywhere">{messageOf(error)}</span>
      {onRetry && <Button onClick={onRetry}>Try again</Button>}
    </div>
  );
}

export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="rounded-lg border border-dashed border-line px-6 py-10">
      <p className="font-medium">{title}</p>
      {children && <div className="mt-1 max-w-[60ch] text-sm text-muted">{children}</div>}
    </div>
  );
}

/** Show loading and error states until data arrives. Old data stays while a refresh fails. */
export function Loaded<Data>({
  query,
  children,
}: {
  query: { data: Data | undefined; error: unknown; refetch: () => unknown };
  children: (data: Data) => ReactNode;
}) {
  if (query.data !== undefined) return children(query.data);
  if (query.error) return <ErrorNote error={query.error} onRetry={() => void query.refetch()} />;
  return <Loading />;
}

export function Pager({
  page,
  onChange,
}: {
  page: { total: number; limit: number; offset: number };
  onChange: (offset: number) => void;
}) {
  const { total, limit, offset } = page;
  if (total <= limit && offset === 0) return null;
  return (
    <nav aria-label="Pages" className="mt-4 flex items-center gap-3 text-sm text-muted">
      <Button disabled={offset === 0} onClick={() => onChange(Math.max(0, offset - limit))}>
        Previous
      </Button>
      <span>
        {Math.min(offset + 1, total)}–{Math.min(offset + limit, total)} of {total}
      </span>
      <Button disabled={offset + limit >= total} onClick={() => onChange(offset + limit)}>
        Next
      </Button>
    </nav>
  );
}

export function Dialog({
  title,
  onClose,
  children,
}: {
  title: string;
  onClose: () => void;
  children: ReactNode;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  const id = useId();
  useEffect(() => {
    ref.current?.showModal?.();
  }, []);
  return (
    <dialog
      ref={ref}
      open={typeof HTMLDialogElement.prototype.showModal !== "function" || undefined}
      aria-labelledby={id}
      onClose={onClose}
      className="m-auto w-[min(32rem,calc(100vw-2rem))] rounded-xl border border-line bg-panel p-6 text-ink backdrop:bg-black/60"
    >
      <h2 id={id} className="mb-4 text-xl font-semibold">
        {title}
      </h2>
      {children}
    </dialog>
  );
}

/** Ask before something is lost. The button repeats the action. */
export function ConfirmDialog({
  title,
  action,
  busy,
  error,
  onConfirm,
  onClose,
  children,
}: {
  title: string;
  action: string;
  busy: boolean;
  error: unknown;
  onConfirm: () => void;
  onClose: () => void;
  children: ReactNode;
}) {
  return (
    <Dialog title={title} onClose={onClose}>
      <p className="mb-5 text-muted">{children}</p>
      <ErrorNote error={error} />
      <div className="mt-4 flex justify-end gap-2">
        <Button onClick={onClose}>Cancel</Button>
        <Button variant="danger" busy={busy} onClick={onConfirm}>
          {action}
        </Button>
      </div>
    </Dialog>
  );
}
