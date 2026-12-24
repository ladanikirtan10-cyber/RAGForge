# Phase 9: Frontend

React and TypeScript, in `frontend/src`, one folder per page.

| Page | What to look at |
|---|---|
| Dashboard | Totals, queries per day, methods used, where the time goes |
| Knowledge bases | Upload, status, metadata and chunks of each document |
| Chat | Streamed answers. Click a citation to see its passage |
| Retrieval explorer | Lines follow each passage from its first rank to its last |
| Chunking lab | Four methods on one text, side by side |
| Evaluation studio | Runs, charts, single questions, report download |
| Settings | Your defaults, the server's configuration, re-indexing |

**Colour means search method** and nothing else: blue for vector, amber for BM25, violet for hybrid, green for
reranked. The four were checked for colour blindness, and every chart has a table.

**Types come from the API.** `npm run api:types` generates them. CI fails if the description is out of date.

## Verify it yourself

After the setup in the [README](../../README.md):

```bash
cd frontend && npm test
```

Expected: 30 tests pass.

## Checked beyond the test suite

- A real browser went through every page against the running containers, from registration to report download.
- axe-core found no WCAG 2.2 AA violation on any page. That covers what a tool can find, not everything.
- No page scrolls sideways at phone width.

## Known limitations

- Dark theme only.
- The session token is in local storage, see [SECURITY.md](../SECURITY.md#known-gaps).
