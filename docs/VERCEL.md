# Running on Vercel

RAGForge also runs on Vercel's free plan. [vercel.json](../vercel.json) puts the interface and the API
behind one address: the interface as static files, the API as a container built from
[docker/vercel.Dockerfile](../docker/vercel.Dockerfile). Every push to `main` is deployed.

## What is different from Docker

Vercel starts servers when requests come in and stops them minutes after the last one. Nothing on their disks
lasts, and several can run at once. `RAGFORGE_STATELESS=true` prepares the API for that:

| | Docker | Vercel |
|---|---|---|
| Uploaded files and vectors | On disk | In PostgreSQL |
| Search index | Loaded at start | Each knowledge base when it is first searched; after that, only documents that changed |
| Indexing and benchmarks | In the background | Before the request ends |
| Language model | Ollama on your machine | Vercel's AI Gateway, so passages leave the server |
| Largest file | 50 MB | 4 MB and one million characters |

Search itself is the same code: the custom NumPy vector store, BM25, fusion and reranking.

## Setting it up

1. On Vercel, import the GitHub repository. Leave the build settings as they are.
2. Under *Storage*, create a Neon database (free) and connect it to the project. This sets
   `DATABASE_URL_UNPOOLED`.
3. Under *Settings → Environment Variables*, add `RAGFORGE_JWT_SECRET` with the output of
   `openssl rand -hex 32`, and `PORT` with the value `8000`.
4. Deploy again.

The AI Gateway needs no key: the API uses the short-lived identity token that Vercel adds to every request.
Answers count against the account's AI Gateway credit. `RAGFORGE_LLM_MODEL` chooses another model.

## Limits

- After a quiet period the first request is slow, because a server has to start and load the models.
- A request may take five minutes. In a test with one processor and 2 GB of memory, as on the free plan, a text
  of 850,000 characters took 54 seconds to index. Large benchmarks belong on your own machine.
- Work that is cut off is marked as failed when the next server starts, ten minutes later at the earliest.
- Request limits are counted per server, so with several servers the real limit is higher.
- The [injection measurements](SECURITY.md#measured) were made with the local default model, not with this one.
- When the AI Gateway credit is used up, searching goes on working but answers fail with a clear message.
