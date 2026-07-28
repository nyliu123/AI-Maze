# Repository Guidelines

## Project Structure & Module Organization

`main.py` is the application entry point. The `maze_ollama/` package contains the implementation:

- `gui.py` coordinates the Tkinter application and simulation state.
- `conversation.py` implements the web-style conversation panel.
- `agent.py` builds Ollama prompts and parses model actions.
- `maze.py` contains maze generation and movement rules.
- `renderer3d.py` renders the first-person view.
- `models.py` and `ollama.py` handle local Ollama discovery and startup.

Tests live in `tests/` and follow the source module names, for example `tests/test_agent.py`. Keep generated files, caches, and experiments out of source modules; `outputs/` and `work/` are intended for local artifacts.

## Build, Test, and Development Commands

```powershell
python main.py
```

Starts Ollama if needed and launches the Tkinter GUI. Install at least one local text model first, such as `ollama pull llama3.2`.

```powershell
python -m unittest discover -s tests -v
```

Runs the complete `unittest` suite.

```powershell
python -m compileall -q main.py maze_ollama tests
```

Performs a fast syntax/import compilation check before submitting changes.

## Coding Style & Naming Conventions

Use Python with four-space indentation and `from __future__ import annotations` in package modules. Follow existing naming: `snake_case` for functions and variables, `PascalCase` for classes, and uppercase names for constants. Add type hints to public functions and non-obvious state. Keep UI rendering, model communication, and maze logic in their existing modules; avoid expanding `gui.py` with unrelated responsibilities. No formatter or linter is configured, so preserve the surrounding style and avoid drive-by reformatting.

## Testing Guidelines

Use the standard-library `unittest` framework. Name files `test_<module>.py`, classes `<Feature>Tests`, and methods `test_<expected_behavior>`. Add regression tests for parser failures, projection boundaries, and widget logic that can run without opening a GUI. Manually verify visible Tkinter changes at common Windows display scaling settings.

## Commit & Pull Request Guidelines

No usable Git history is included in this workspace, so no repository-specific commit convention can be inferred. Use short imperative subjects, for example `Fix combobox mouse-wheel callback`. Keep commits focused. Pull requests should explain behavior changes, list verification commands, link relevant issues, and include screenshots or a short recording for GUI changes.

## Configuration & Safety

Use `--host` for non-default Ollama endpoints. Do not commit credentials, downloaded model data, local caches, or machine-specific paths.
