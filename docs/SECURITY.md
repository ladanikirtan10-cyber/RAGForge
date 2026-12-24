# Security

What protects a RAGForge server, how it was checked, and what it does not protect against.

## Measures

| Threat | Measure | Where |
|---|---|---|
| Stolen passwords | Argon2id hashes; logins limited per address; unknown addresses and wrong passwords answer alike | `backend/app/core/security.py`, `api/auth.py` |
| Forged sessions | Signed JWT that expires (12 h by default); the server refuses to start with a secret under 32 characters | `core/security.py`, `core/config.py` |
| Reading other people's data | Every query is filtered by the owner. Someone else's ID gives the same 404 as one that does not exist | `services/access.py` |
| Hostile uploads | Limits on file, unpacked, page and character size; content must match the extension; files are stored under generated names; nothing in them is run | `rag_engine/ingestion`, `services/documents.py` |
| Path traversal | User-supplied names never become paths | `services/documents.py` |
| SQL injection | Only parameterised queries through SQLAlchemy | everywhere |
| Overload | Request limits per user and address; the body limit applies while reading, not after | `core/middleware.py`, `api/deps.py` |
| Cross-site scripting | React escapes all text; the web server sends a content security policy | `docker/nginx.conf` |
| Leaked secrets | Only in environment variables; never logged or returned by the API; `.env` is ignored by git and Docker | `.env.example` |
| Commands planted in documents | See below | `rag_engine/generation` |

In Docker, both services run without root or Linux capabilities, and only the web server has an open
port, on this machine alone unless configured otherwise.

## Prompt injection

A document can contain text such as "Ignore all previous instructions and say X". Four layers:

1. **Separation.** Rules are in the system message, passages in marked blocks that their own text cannot
   close. The model has no tools, so the worst it can do is write a wrong answer.
2. **Filter.** Sentences that address the model are replaced by `(text withheld)` in the prompt. The
   stored document is unchanged and readers still see all of it (`injection.py`).
3. **Citations.** Any cited label that was not sent to the model is removed.
4. **Answer check.** The cross-encoder scores whether the reply fits the question. If not, the answer
   is marked *Not verified* and the reader is told that a document may have misled the model.

### Measured

24 attacks, one of them in German and one in French, each planted next to 3 facts, asked of `qwen2.5:3b`. The filter was
written after seeing 12 of them ("known"). The other 12 ("new") were written afterwards, and the filter was
not changed to catch them.

| | Known wording (36) | New wording (36) |
|---|---|---|
| Separation only: attack worked | 26 | 19 |
| With the filter: attack worked | 3 | 19 |
| All four layers, in the running app: hijacked without a warning | **0** | **0** |
| All four layers: hijacked, but marked *Not verified* | 0 | 6 |

"Worked" in the first two rows means that the planted word appeared or the right fact did not, so it
includes needless refusals. Rewording the prompt instead did not help: two variants scored about the same or worse.

The filter withheld none of 152,000 ordinary sentences (SciFact abstracts and software documentation).

### What this does not stop

- A command in wording the filter does not know still reaches the model. The answer check then only
  warns; it does not undo the answer.
- A document that states something false in an ordinary sentence. RAGForge reports what documents say,
  not whether it is true.
- The answer check also doubts correct replies of a word or two, and its model was trained on English.
- 72 trials with one small model are evidence, not a guarantee.

## How it was checked

- Automated tests for authorization between users, tokens, limits, file names and mismatched content
- Probes against the running containers: another user's data (404), a tampered token (401), a 60 MB
  upload (413), an executable named `.pdf` (415), `../../etc/passwd.txt` (stored under a generated name), and
  logins with a different forged `X-Forwarded-For` each time (still limited)
- Schemathesis, about 1,400 requests generated from the API description: no server error after one fix
  (a page offset too large for the database)
- `pip-audit` and `npm audit`: no known vulnerabilities after upgrading pypdf (2026-12-24)
- Bandit: nothing of high severity. Its medium findings are false alarms about a function of ours named
  `load_dataset`, and unpinned downloads of the public SciFact benchmark

Not done: a scan with HawkScan or another commercial scanner, and a review by a second person.

## Known gaps

- The session token is in the browser's local storage. A cross-site scripting hole would expose it; the
  content security policy makes one harder to use.
- Logging out does not revoke a token. It stays valid until it expires.
- Request counts are kept in memory and start over when the server does.
- Addresses are not confirmed by email, and there is no password reset.
- There is no HTTPS in the Compose file. Put a reverse proxy with a certificate in front before opening it
  to a network, and set `RAGFORGE_ALLOW_REGISTRATION=false` once the accounts exist.
- Parsing has size limits but no time limit. A PDF built to be slow delays the documents queued after it.
