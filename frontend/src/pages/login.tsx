import { useState, type FormEvent } from "react";

import { http, session } from "../api/client";
import type { Token } from "../api/types";
import { Logo } from "../components/layout";
import { Button, ErrorNote, TextField } from "../components/ui";

export function LoginPage() {
  const [isNew, setIsNew] = useState(false);
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const action = isNew ? "Create account" : "Log in";

  async function submit(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const path = isNew ? "/auth/register" : "/auth/login";
      const { data } = await http.post<Token>(path, { email, password });
      session.start(data.access_token);
    } catch (failure) {
      setError(failure);
      setBusy(false);
    }
  }

  return (
    <main className="grid min-h-dvh items-center gap-12 px-6 py-10 lg:grid-cols-[1.2fr_1fr] lg:px-20">
      <div className="max-w-xl">
        <Logo />
        <h1 className="mt-10 text-4xl leading-tight font-semibold sm:text-5xl">
          Build. Retrieve. Rank. Generate.
        </h1>
        <p className="mt-5 max-w-[55ch] text-lg text-muted">
          Ask questions about your own documents, and see for every answer which passages were
          found, how they were ranked and which ones it cites.
        </p>
      </div>
      <form
        onSubmit={submit}
        className="w-full max-w-md space-y-4 rounded-xl border border-line bg-panel p-6 sm:p-8"
      >
        <h2 className="text-xl font-semibold">{action}</h2>
        <TextField
          label="Email"
          type="email"
          autoComplete="email"
          required
          value={email}
          onChange={(event) => setEmail(event.target.value)}
        />
        <TextField
          label="Password"
          type="password"
          autoComplete={isNew ? "new-password" : "current-password"}
          required
          minLength={isNew ? 10 : undefined}
          maxLength={128}
          hint={isNew ? "At least 10 characters" : undefined}
          value={password}
          onChange={(event) => setPassword(event.target.value)}
        />
        <ErrorNote error={error} />
        <Button type="submit" variant="primary" busy={busy} className="w-full">
          {action}
        </Button>
        <button
          type="button"
          className="text-sm text-muted underline hover:text-ink"
          onClick={() => {
            setIsNew(!isNew);
            setError(null);
          }}
        >
          {isNew ? "I already have an account" : "Create an account"}
        </button>
      </form>
    </main>
  );
}
