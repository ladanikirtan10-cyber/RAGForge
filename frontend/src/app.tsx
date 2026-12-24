import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { lazy, useEffect, useState, useSyncExternalStore } from "react";
import { Route, Routes } from "react-router";

import { ApiError, session } from "./api/client";
import { Layout } from "./components/layout";
import { LoginPage } from "./pages/login";
import { NotFoundPage } from "./pages/not-found";

const DashboardPage = lazy(() => import("./dashboard/page"));
const KnowledgePage = lazy(() => import("./document-manager/page"));
const ChatPage = lazy(() => import("./chat/page"));
const ExplorerPage = lazy(() => import("./retrieval-explorer/page"));
const ChunkingPage = lazy(() => import("./chunking-lab/page"));
const EvaluationPage = lazy(() => import("./evaluation/page"));
const SettingsPage = lazy(() => import("./pages/settings"));

function subscribe(onChange: () => void) {
  window.addEventListener("session", onChange);
  window.addEventListener("storage", onChange); // logged in or out in another tab
  return () => {
    window.removeEventListener("session", onChange);
    window.removeEventListener("storage", onChange);
  };
}

const createClient = () =>
  new QueryClient({
    defaultOptions: {
      queries: {
        // Asking again only helps if the server was not there.
        retry: (failures, error) =>
          failures < 2 && error instanceof ApiError && error.code === "unreachable",
      },
    },
  });

export function App() {
  const token = useSyncExternalStore(subscribe, () => session.token);
  if (!token) return <LoginPage />;
  // The key gives every login its own cache, so nobody sees data of the previous account.
  return <Workspace key={token} />;
}

function Workspace() {
  const [client] = useState(createClient);
  useEffect(() => () => client.clear(), [client]);
  return (
    <QueryClientProvider client={client}>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<DashboardPage />} />
          <Route path="knowledge" element={<KnowledgePage />} />
          <Route path="chat/:conversationId?" element={<ChatPage />} />
          <Route path="explorer" element={<ExplorerPage />} />
          <Route path="chunking" element={<ChunkingPage />} />
          <Route path="evaluation/:runId?" element={<EvaluationPage />} />
          <Route path="settings" element={<SettingsPage />} />
          <Route path="*" element={<NotFoundPage />} />
        </Route>
      </Routes>
    </QueryClientProvider>
  );
}
