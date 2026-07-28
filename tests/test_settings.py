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
            path.write_text(json.dumps({"model_name": "custom", "cli_defaults": {"width": 12}}), encoding="utf-8")

            settings = load_settings(path)

        self.assertEqual(settings["model_name"], "custom")
        self.assertEqual(settings["cli_defaults"]["width"], 12)
        self.assertEqual(settings["cli_defaults"]["height"], 8)
