from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from maze_ollama.settings import load_settings


class SettingsTests(unittest.TestCase):
    def test_merges_partial_cli_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "settings.json")
            path.write_text(
                json.dumps(
                    {
                        "online_model": {
                            "model_provider": "Anthropic",
                            "model_name": "custom",
                        },
                        "cli_defaults": {"width": 12},
                    }
                ),
                encoding="utf-8",
            )

            settings = load_settings(path)

        self.assertEqual(settings["online_model"]["model_name"], "custom")
        self.assertEqual(settings["online_model"]["api_key"], "")
        self.assertEqual(settings["cli_defaults"]["width"], 12)
        self.assertEqual(settings["cli_defaults"]["height"], 8)
        self.assertEqual(settings["online_model"]["model_provider"], "anthropic")

    def test_rejects_unknown_model_provider(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "settings.json")
            path.write_text(
                json.dumps({"online_model": {"model_provider": "unknown"}}),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "model_provider"):
                load_settings(path)

    def test_rejects_non_object_online_model(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "settings.json")
            path.write_text(json.dumps({"online_model": "openai"}), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "online_model"):
                load_settings(path)
