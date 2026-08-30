from __future__ import annotations

import argparse
import sys

from maze_ollama.settings import load_settings


def main() -> None:
    settings = load_settings()
    online_model = settings["online_model"]
    cli_defaults = settings["cli_defaults"]
    parser = argparse.ArgumentParser(
        description="Control a maze robot with AI",
        formatter_class=lambda prog: argparse.ArgumentDefaultsHelpFormatter(
            prog,
            max_help_position=32,
        ),
    )
    parser.add_argument("--width", type=int, default=cli_defaults["width"], help="Set the maze width")
    parser.add_argument("--height", type=int, default=cli_defaults["height"], help="Set the maze height")
    parser.add_argument("--seed", type=int, default=cli_defaults["seed"], help="Set the maze generation seed")
    parser.add_argument(
        "--host",
        default=cli_defaults["host"],
        help="Ollama URL",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=cli_defaults["max_steps"],
        help="Maximum actions per maze run",
    )
    parser.add_argument(
        "--context-size",
        type=int,
        default=cli_defaults["context_size"],
        help="Ollama context window size",
    )
    parser.add_argument(
        "--thinking-timeout",
        type=float,
        default=cli_defaults["thinking_timeout_seconds"],
        help="Maximum Ollama thinking time in seconds",
    )
    parser.add_argument(
        "--model-provider",
        choices=("openai", "anthropic"),
        default=online_model["model_provider"],
        help="Hosted model API provider",
    )
    parser.add_argument("--model-name", default=online_model["model_name"], help="Hosted model name")
    parser.add_argument(
        "--api-key",
        default=argparse.SUPPRESS,
        help="Hosted model API key (otherwise loaded from settings.json)",
    )
    parser.add_argument("--base-url", default=online_model["base_url"], help="Hosted model API base URL")
    args = parser.parse_args()
    if not hasattr(args, "api_key"):
        args.api_key = online_model["api_key"]
    from maze_ollama.gui import launch_gui

    try:
        launch_gui(args)
    except Exception as exc:
        print(f"Unable to start the GUI: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
