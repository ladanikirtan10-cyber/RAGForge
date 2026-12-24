/** Short names for the types generated from the backend's API description. */
import type { components } from "./schema";

type Schemas = components["schemas"];

export type Activity = Schemas["Activity"];
export type ChunkingStrategy = Schemas["ChunkingStrategy"];
export type ChunkingPreview = Schemas["ChunkingPreviewResponse"];
export type ChunkingPreviewRequest = Schemas["ChunkingPreviewRequest"];
export type Citation = Schemas["CitationResponse"];
export type Conversation = Schemas["ConversationResponse"];
export type ConversationDetail = Schemas["ConversationDetail"];
export type Dataset = Schemas["DatasetResponse"];
export type Document = Schemas["DocumentResponse"];
export type DocumentChunk = Schemas["ChunkResponse"];
export type Evaluation = Schemas["EvaluationResponse"];
export type EvaluationDetail = Schemas["EvaluationDetail"];
export type EvaluationRequest = Schemas["EvaluationRequest"];
export type Experiment = Schemas["ExperimentResponse"];
export type Health = Schemas["HealthResponse"];
export type KnowledgeBase = Schemas["KnowledgeBaseResponse"];
export type KnowledgeBaseCreate = Schemas["KnowledgeBaseCreate"];
export type Mode = Schemas["RetrievalMode"];
export type Models = Schemas["ModelsResponse"];
export type Overview = Schemas["OverviewResponse"];
export type Passage = Schemas["PassageResponse"];
export type Performance = Schemas["PerformanceAnalytics"];
export type Preferences = Required<Schemas["Preferences"]>;
export type QueryRequest = Schemas["QueryRequest"];
export type QueryResult = Schemas["QueryResponse"];
export type Retrieval = Schemas["RetrievalResponse"];
export type RetrievalAnalytics = Schemas["RetrievalAnalytics"];
export type Settings = Schemas["SettingsResponse"];
export type Token = Schemas["TokenResponse"];
export type User = Schemas["UserResponse"];

export interface Page<Item> {
  items: Item[];
  total: number;
  limit: number;
  offset: number;
}
