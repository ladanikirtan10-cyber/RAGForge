import {
  Files,
  Gauge,
  LogOut,
  Menu,
  MessageSquareText,
  Route,
  Scissors,
  Settings,
  SquareCheckBig,
  X,
} from "lucide-react";
import { Suspense, useState } from "react";
import { NavLink, Outlet } from "react-router";

import { session } from "../api/client";
import { useHealth, useMe } from "../api/hooks";
import { Loading } from "./ui";

const LINKS = [
  { to: "/", label: "Dashboard", icon: Gauge },
  { to: "/knowledge", label: "Knowledge bases", icon: Files },
  { to: "/chat", label: "Chat", icon: MessageSquareText },
  { to: "/explorer", label: "Retrieval explorer", icon: Route },
  { to: "/chunking", label: "Chunking lab", icon: Scissors },
  { to: "/evaluation", label: "Evaluation studio", icon: SquareCheckBig },
  { to: "/settings", label: "Settings", icon: Settings },
];

/** Two searches that merge into one result. */
export function Logo() {
  return (
    <span className="flex items-center gap-2.5 text-lg font-bold" style={{ fontStretch: "115%" }}>
      <svg viewBox="4 5 24 22" className="w-7" aria-hidden fill="none" strokeWidth="3">
        <path d="M6 9C15 9 14 16 20 16" className="stroke-vector" strokeLinecap="round" />
        <path d="M6 23C15 23 14 16 20 16" className="stroke-bm25" strokeLinecap="round" />
        <path d="M20 16h6" className="stroke-hybrid" strokeLinecap="round" />
      </svg>
      RAGForge
    </span>
  );
}

export function Layout() {
  const [open, setOpen] = useState(false);
  const me = useMe();
  return (
    <div className="lg:grid lg:min-h-dvh lg:grid-cols-[15rem_1fr]">
      <a
        href="#content"
        className="sr-only z-20 rounded bg-ink px-3 py-2 text-ground focus:not-sr-only focus:absolute focus:m-2"
      >
        Skip to content
      </a>
      <div className="border-b border-line bg-panel px-4 py-3 lg:border-r lg:border-b-0 lg:py-6">
        <div className="lg:sticky lg:top-6 lg:flex lg:h-[calc(100dvh-3rem)] lg:flex-col">
          <div className="flex items-center justify-between lg:px-3">
            <Logo />
            <button
              type="button"
              className="rounded-md p-2 hover:bg-raised lg:hidden"
              aria-expanded={open}
              aria-controls="navigation"
              aria-label={open ? "Close menu" : "Open menu"}
              onClick={() => setOpen(!open)}
            >
              {open ? <X className="size-5" /> : <Menu className="size-5" />}
            </button>
          </div>
          <div
            id="navigation"
            className={`${open ? "flex" : "hidden"} mt-4 flex-1 flex-col lg:mt-8 lg:flex`}
          >
            <nav aria-label="Main">
              <ul className="space-y-0.5">
                {LINKS.map(({ to, label, icon: Icon }) => (
                  <li key={to}>
                    <NavLink
                      to={to}
                      end={to === "/"}
                      onClick={() => setOpen(false)}
                      className="flex min-h-10 items-center gap-3 rounded-md px-3 text-sm text-muted hover:text-ink aria-[current=page]:bg-raised aria-[current=page]:font-medium aria-[current=page]:text-ink"
                    >
                      <Icon className="size-4.5" aria-hidden />
                      {label}
                    </NavLink>
                  </li>
                ))}
              </ul>
            </nav>
            <div className="mt-6 space-y-3 px-3 text-sm lg:mt-auto">
              <EngineState />
              <p className="truncate text-muted" title={me.data?.email}>
                {me.data?.email}
              </p>
              <button
                type="button"
                className="flex items-center gap-2 text-muted hover:text-ink"
                onClick={() => session.end()}
              >
                <LogOut className="size-4" aria-hidden />
                Log out
              </button>
            </div>
          </div>
        </div>
      </div>
      <main id="content" className="min-w-0 px-4 py-6 sm:px-8 lg:px-10 lg:py-9">
        <div className="mx-auto max-w-6xl">
          <Suspense fallback={<Loading />}>
            <Outlet />
          </Suspense>
        </div>
      </main>
    </div>
  );
}

/** Says something only while the search engine cannot be used. */
function EngineState() {
  const { data, isError } = useHealth();
  const problem = isError
    ? "The server cannot be reached."
    : data?.database === "unavailable"
      ? "The database is down."
      : data?.engine === "loading"
        ? "Models are loading. Searches will wait."
        : data?.engine === "failed"
          ? "The models could not be loaded. See the server log."
          : null;
  return (
    <p role="status" className="text-caution empty:hidden">
      {problem}
    </p>
  );
}
