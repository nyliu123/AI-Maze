from __future__ import annotations

import json
from urllib import request


EMBEDDING_MARKERS = (
    "embed",
    "embedding",
    "bge",
    "e5-",
    "e5_",
    "minilm",
    "nomic-bert",
)


def list_llm_models(host: str, timeout: float = 5) -> list[str]:
    """Return locally available models that can be used for text generation."""
    url = host.rstrip("/") + "/api/tags"
    req = request.Request(url, headers={"Accept": "application/json"})
    with request.urlopen(req, timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8"))

    models = []
    for item in data.get("models", []):
        name = item.get("name") or item.get("model")
        if not name or _looks_like_embedding_model(item):
            continue
        models.append(name)
    return sorted(set(models), key=str.casefold)


def _looks_like_embedding_model(model: dict) -> bool:
    details = model.get("details") or {}
    capabilities = {str(value).lower() for value in model.get("capabilities", [])}
    if capabilities:
        return not bool(capabilities & {"completion", "generate", "chat"})
    searchable = " ".join(
        str(value).lower()
        for value in (model.get("name"), model.get("model"), details.get("family"), *(details.get("families") or []))
        if value
    )
    return any(marker in searchable for marker in EMBEDDING_MARKERS)
