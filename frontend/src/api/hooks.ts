/** Everything the pages read from and change on the server. */
import {
  keepPreviousData,
  useMutation,
  useQuery,
  useQueryClient,
  type QueryKey,
} from "@tanstack/react-query";

import { http } from "./client";
import type * as Api from "./types";

const POLL_MS = 1000;

const get = async <Result>(path: string, params?: object): Promise<Result> =>
  (await http.get<Result>(path, { params })).data;

/** A mutation that afterwards refreshes every query whose key starts with one of `stale`. */
function useChange<Input, Result>(run: (input: Input) => Promise<Result>, stale: QueryKey[]) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: run,
    onSettled: () =>
      Promise.all(stale.map((queryKey) => client.invalidateQueries({ queryKey }))),
  });
}

export const useMe = () =>
  useQuery({ queryKey: ["me"], queryFn: () => get<Api.User>("/auth/me"), staleTime: Infinity });

export const useHealth = () =>
  useQuery({
    queryKey: ["health"],
    queryFn: async () =>
      // A 503 still says what is wrong.
      (await http.get<Api.Health>("/health", { validateStatus: (s) => s === 200 || s === 503 }))
        .data,
    refetchInterval: (query) => (query.state.data?.engine === "ready" ? 30_000 : 3000),
  });

// Knowledge bases

export const useKnowledgeBases = () =>
  useQuery({
    queryKey: ["knowledge-bases"],
    queryFn: () => get<Api.KnowledgeBase[]>("/knowledge-bases"),
  });

export const useCreateKnowledgeBase = () =>
  useChange(
    async (body: Api.KnowledgeBaseCreate) =>
      (await http.post<Api.KnowledgeBase>("/knowledge-bases", body)).data,
    [["knowledge-bases"], ["analytics"]],
  );

export const useUpdateKnowledgeBase = () =>
  useChange(
    async ({ id, ...body }: { id: string } & Partial<Api.KnowledgeBaseCreate>) =>
      (await http.patch<Api.KnowledgeBase>(`/knowledge-bases/${id}`, body)).data,
    [["knowledge-bases"]],
  );

export const useDeleteKnowledgeBase = () =>
  useChange(
    (id: string) => http.delete(`/knowledge-bases/${id}`),
    [["knowledge-bases"], ["documents"], ["conversations"], ["evaluations"], ["analytics"]],
  );

export const useReindexKnowledgeBase = () =>
  useChange(
    async (id: string) =>
      (await http.post<{ queued: number }>(`/knowledge-bases/${id}/reindex`)).data,
    [["documents"], ["knowledge-bases"]],
  );

// Documents

export const isBusy = (document: Api.Document) =>
  document.status === "pending" || document.status === "processing";

export function useDocuments(filter: {
  knowledge_base_id?: string;
  search?: string;
  status?: string;
  limit?: number;
  offset?: number;
}) {
  return useQuery({
    queryKey: ["documents", filter],
    queryFn: () => get<Api.Page<Api.Document>>("/documents", filter),
    enabled: filter.knowledge_base_id !== "",
    placeholderData: keepPreviousData,
    refetchInterval: (query) => (query.state.data?.items.some(isBusy) ? POLL_MS : false),
  });
}

export const useUpload = () =>
  useMutation({
    mutationFn: async (input: {
      knowledgeBaseId: string;
      file: File;
      onProgress: (share: number) => void;
    }) => {
      const form = new FormData();
      form.append("knowledge_base_id", input.knowledgeBaseId);
      form.append("file", input.file);
      const response = await http.post<Api.Document>("/documents/upload", form, {
        onUploadProgress: ({ progress }) => input.onProgress(progress ?? 0),
      });
      return response.data;
    },
  });

export const useDeleteDocument = () =>
  useChange(
    (id: string) => http.delete(`/documents/${id}`),
    [["documents"], ["knowledge-bases"], ["analytics"]],
  );

export const useReindexDocument = () =>
  useChange((id: string) => http.post(`/documents/${id}/reindex`), [["documents"]]);

export const useDocumentChunks = (id: string, offset: number, limit: number) =>
  useQuery({
    queryKey: ["documents", id, "chunks", offset, limit],
    queryFn: () =>
      get<Api.Page<Api.DocumentChunk>>(`/documents/${id}/chunks`, { offset, limit }),
    placeholderData: keepPreviousData,
  });

// Conversations and queries

export const useConversations = (knowledgeBaseId: string, limit: number) =>
  useQuery({
    queryKey: ["conversations", "list", knowledgeBaseId, limit],
    queryFn: () =>
      get<Api.Page<Api.Conversation>>("/conversations", {
        knowledge_base_id: knowledgeBaseId,
        limit,
      }),
    enabled: knowledgeBaseId !== "",
    placeholderData: keepPreviousData,
  });

export const useConversation = (id: string | undefined) =>
  useQuery({
    queryKey: ["conversations", id],
    queryFn: () => get<Api.ConversationDetail>(`/conversations/${id}`),
    enabled: id !== undefined,
  });

export const useDeleteConversation = () =>
  useChange((id: string) => http.delete(`/conversations/${id}`), [["conversations", "list"]]);

export const useClearConversation = () =>
  useChange((id: string) => http.delete(`/conversations/${id}/messages`), [["conversations"]]);

export const useRetrieval = (queryId: string | undefined) =>
  useQuery({
    queryKey: ["retrieval", queryId],
    queryFn: () => get<Api.Retrieval>(`/query/${queryId}/retrieval`),
    enabled: queryId !== undefined,
  });

export async function search(request: Api.QueryRequest): Promise<Api.Retrieval> {
  const { data } = await http.post<Api.QueryResult>("/query", { ...request, generate: false });
  return get<Api.Retrieval>(`/query/${data.id}/retrieval`);
}

// Chunking

export const previewChunks = async (body: Api.ChunkingPreviewRequest) =>
  (await http.post<Api.ChunkingPreview>("/chunking/preview", body)).data;

// Evaluation

const isRunning = (run: Api.Evaluation) => run.status === "queued" || run.status === "running";

export const useDatasets = () =>
  useQuery({
    queryKey: ["datasets"],
    queryFn: () => get<Api.Dataset[]>("/evaluation/datasets"),
    staleTime: Infinity,
  });

export const useEvaluations = (offset: number, limit: number) =>
  useQuery({
    queryKey: ["evaluations", "list", offset, limit],
    queryFn: () => get<Api.Page<Api.Evaluation>>("/evaluation/results", { offset, limit }),
    placeholderData: keepPreviousData,
    refetchInterval: (query) => (query.state.data?.items.some(isRunning) ? POLL_MS : false),
  });

export const useEvaluation = (id: string | undefined) =>
  useQuery({
    queryKey: ["evaluations", id],
    queryFn: () => get<Api.EvaluationDetail>(`/evaluation/results/${id}`),
    enabled: id !== undefined,
    refetchInterval: (query) =>
      query.state.data && isRunning(query.state.data) ? POLL_MS : false,
  });

export const useRunEvaluation = () =>
  useChange(
    async (body: Api.EvaluationRequest) =>
      (await http.post<Api.Evaluation>("/evaluation/run", body)).data,
    [["evaluations", "list"]],
  );

// Analytics and settings

export const useOverview = () =>
  useQuery({
    queryKey: ["analytics", "overview"],
    queryFn: () => get<Api.Overview>("/analytics/overview"),
    refetchInterval: ({ state }) => {
      const counts = state.data?.documents_by_status;
      return counts?.pending || counts?.processing ? 2 * POLL_MS : false;
    },
  });

export const useRetrievalAnalytics = () =>
  useQuery({
    queryKey: ["analytics", "retrieval"],
    queryFn: () => get<Api.RetrievalAnalytics>("/analytics/retrieval"),
  });

export const usePerformance = () =>
  useQuery({
    queryKey: ["analytics", "performance"],
    queryFn: () => get<Api.Performance>("/analytics/performance"),
  });

export const useSettings = () =>
  useQuery({ queryKey: ["settings"], queryFn: () => get<Api.Settings>("/settings") });

export const useModels = () =>
  useQuery({ queryKey: ["settings", "models"], queryFn: () => get<Api.Models>("/settings/models") });

export const usePreferences = () =>
  useQuery({
    queryKey: ["preferences"],
    queryFn: () => get<Api.Preferences>("/settings/preferences"),
    staleTime: 60_000,
  });

export const useSavePreferences = () =>
  useChange(
    async (body: Api.Preferences) =>
      (await http.put<Api.Preferences>("/settings/preferences", body)).data,
    [["preferences"]],
  );
