from __future__ import annotations

import json
from pathlib import Path


DEFAULT_SETTINGS = {
    "online_model": {
        "model_provider": "openai",
        "model_name": "gpt-4.1-mini",
        "api_key": "",
        "base_url": "https://api.openai.com/v1",
    },
    "cli_defaults": {
        "width": 8,
        "height": 8,
        "seed": 7,
        "host": "http://localhost:11434",
        "max_steps": 100,
        "context_size": 32768,
        "thinking_timeout_seconds": 600,
    },
}


def load_settings(path: str | Path = "settings.json") -> dict:
    """Load settings while retaining defaults for omitted values."""
    settings = {
        **DEFAULT_SETTINGS,
        "online_model": dict(DEFAULT_SETTINGS["online_model"]),
        "cli_defaults": dict(DEFAULT_SETTINGS["cli_defaults"]),
    }
    settings_path = Path(path)
    if not settings_path.exists():
        return settings
    with settings_path.open(encoding="utf-8") as stream:
        loaded = json.load(stream)
    if not isinstance(loaded, dict):
        raise ValueError("settings.json must contain a JSON object")
    online_model = loaded.get("online_model")
    if online_model is not None:
        if not isinstance(online_model, dict):
            raise ValueError("settings.json online_model must contain a JSON object")
        for key in ("model_provider", "model_name", "api_key", "base_url"):
            if key in online_model:
                settings["online_model"][key] = online_model[key]
    provider = settings["online_model"]["model_provider"]
    if not isinstance(provider, str) or provider.lower() not in {"openai", "anthropic"}:
        raise ValueError("settings.json online_model.model_provider must be 'openai' or 'anthropic'")
    settings["online_model"]["model_provider"] = provider.lower()
    cli_defaults = loaded.get("cli_defaults")
    if cli_defaults is not None:
        if not isinstance(cli_defaults, dict):
            raise ValueError("settings.json cli_defaults must contain a JSON object")
        settings["cli_defaults"].update(cli_defaults)
    return settings
