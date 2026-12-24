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

Three things could not be tested in the environment this was built in:

- **The PyTorch index in the Dockerfile.** Its download host was blocked. The image was built with the same PyTorch
  version from PyPI instead (`TORCH_INDEX=https://pypi.org/simple`), which is far larger.
- **Model downloads inside the containers.** They had no internet access, so the models were copied into the volumes.
- **The CI workflow on GitHub.** Its syntax was checked with actionlint and its commands were run by hand, but it
  has not run there yet.
