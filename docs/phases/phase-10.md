# Phase 10: Hardening and deployment

| File | What it does |
|---|---|
| `docker-compose.yml` | Database, backend, web server and Ollama |
| `docker/` | The two images and the web server's configuration |
| `constraints.txt` | The exact package versions that were tested |
| `.github/workflows/ci.yml` | Lint, types, tests, builds, and a start of the containers |

The security review is in [SECURITY.md](../SECURITY.md). It found and fixed three problems: a planted command that
the model obeyed, a pypdf version with a known vulnerability, and a server error for huge page offsets.

## Verify it yourself

After the setup in the [README](../../README.md):

```bash
docker compose up --build --detach --wait db backend frontend
```

Expected: three healthy containers, and RAGForge at <http://localhost:8080>.

## What was tested

In a clean clone: both images build, all containers become healthy, a browser goes through every page, and
accounts, documents and vectors survive `docker compose down` and a new start.

On GitHub, CI built the images on a clean machine and started them. That covers the default PyTorch index and the
download of the retrieval models.

Not tested: the first download of the language model by the Ollama container. The environment this was built in had
no internet access inside containers, so the model was copied into the volume, and CI runs without a language model.
