import { useSearchParams } from "react-router";

import { useKnowledgeBases } from "../api/hooks";

const KEY = "ragforge.knowledge-base";

/** The knowledge base being worked on: from the address, else the last one used, else the first. */
export function useSelectedKnowledgeBase() {
  const [params, setParams] = useSearchParams();
  const query = useKnowledgeBases();
  const all = query.data ?? [];
  const wanted = params.get("kb") ?? localStorage.getItem(KEY);
  const selected = all.find((item) => item.id === wanted) ?? all[0];
  const select = (id: string) => {
    localStorage.setItem(KEY, id);
    setParams({ kb: id }, { replace: true });
  };
  return { query, all, selected, id: selected?.id ?? "", select };
}
