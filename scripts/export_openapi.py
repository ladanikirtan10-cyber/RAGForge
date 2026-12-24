"""Write the API description from which the frontend's types are generated.

Run ``npm run api:types`` in ``frontend/`` after changing the API.
"""

import json
import sys
from pathlib import Path

from pydantic import SecretStr

from backend.app.core.config import Settings
from backend.app.main import create_app

TARGET = Path(__file__).resolve().parents[1] / "frontend" / "openapi.json"


def main() -> int:
    """Run the command. No database or model is needed."""
    settings = Settings(database_url="postgresql+psycopg://", jwt_secret=SecretStr("-" * 32))
    TARGET.write_text(json.dumps(create_app(settings).openapi(), indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {TARGET}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
