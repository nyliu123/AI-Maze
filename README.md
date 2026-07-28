# AI Maze

AI Maze is a Tkinter maze visualizer that can be controlled by a local Ollama model, an OpenAI-compatible Chat Completions API, a deterministic depth-first search solver, or the keyboard.

The interface provides a centered bird's-eye view, an animated first-person player view, run controls, collision and action counters, and a live conversation panel for language-model navigators. The conversation panel is hidden for the DFS solver and in manual mode.

## Features

- Randomized perfect-maze generation with configurable dimensions and seed.
- Ollama model discovery with embedding models filtered out and each controller marked `(local)`.
- OpenAI-compatible model support using JSON Schema structured output and marked `(online)`.
- An offline `Simple DFS (policy)` navigator that requires no model service or API key.
- Automatic, single-step, and manual navigation modes.
- `W/A/D` and arrow-key controls in manual mode.
- Animated movement, turning, and wall collisions in both views.
- Full conversation history, model-thinking display, output repair, and retry feedback for language models.
- Pause and continue support. Continuing a cancelled request reuses its latest system message instead of adding a duplicate conversation bubble.

## Requirements

- Python 3.10 or newer.
- Tkinter, normally included with standard Windows Python installations.
- Optional: [Ollama](https://ollama.com/) and at least one downloaded chat model.
- Optional: an OpenAI or OpenAI-compatible API key.

The project uses only the Python standard library at runtime.

## Quick Start

Run the application from the repository root:

```powershell
python main.py
```

`Simple DFS (policy)` is always available, so the application can run without Ollama or an API key.

### Ollama

Download a text-generation model, then start the application:

```powershell
ollama pull llama3.2
python main.py
```

At startup, the application attempts to connect to the configured Ollama host and starts the local Ollama service when necessary. Available text models are added to the navigator selector. If Ollama is unavailable, the application still opens with DFS and OpenAI-compatible options.

### OpenAI-Compatible API

Edit `settings.json` and provide the model, key, and API base URL:

```json
{
  "model_name": "gpt-4.1-mini",
  "api_key": "YOUR_API_KEY",
  "base_url": "https://api.openai.com/v1",
  "cli_defaults": {
    "width": 8,
    "height": 8,
    "seed": 7,
    "host": "http://localhost:11434",
    "max_steps": 100,
    "context_size": 32768
  }
}
```

Select `<model_name> (online)` in the navigator list after starting the application. Ollama controllers use the `<model_name> (local)` label. Controller routing is determined by the `(online)`, `(local)`, or `(policy)` suffix. The API implementation calls `<base_url>/chat/completions` and requests one maze action using a strict JSON Schema response format.

Do not commit a real API key. The `--api-key` command-line option can override the configured key without exposing its value in `--help` output.

## Configuration and CLI Options

Values in `settings.json` provide the application defaults. Explicit command-line arguments take precedence.

| Option             | Purpose                        | Shipped default               |
| ------------------ | ------------------------------ | ----------------------------- |
| `--width`        | Maze width in cells            | `8`                         |
| `--height`       | Maze height in cells           | `8`                         |
| `--seed`         | Maze generation seed           | `8`                         |
| `--host`         | Ollama service URL             | `http://localhost:11434`    |
| `--max-steps`    | Maximum actions in one run     | `100`                       |
| `--context-size` | Ollama context-window size     | `32768`                     |
| `--model-name`   | OpenAI-compatible model name   | `gpt-4.1-mini`              |
| `--api-key`      | OpenAI-compatible API key      | Loaded from`settings.json`  |
| `--base-url`     | OpenAI-compatible API base URL | `https://api.openai.com/v1` |

Example:

```powershell
python main.py --width 12 --height 10 --seed 42 --max-steps 200
```

## Navigation Modes

### Language Models

Ollama and OpenAI-compatible navigators receive observations containing:

- The initial position and heading.
- The distance to the wall directly ahead.
- Visible start or goal landmarks directly ahead.
- Immediate left and right wall states.
- Left and right wall states for every reachable cell in the forward corridor.
- Collision feedback and model-output correction messages when applicable.

The model must return exactly one action:

```json
{"action": "left"}
```

```json
{"action": "right"}
```

```json
{"action": "forward"}
```

`left` and `right` rotate the player 90 degrees. `forward` moves exactly one cell. Common formatting mistakes are repaired when possible; invalid output is displayed and retried automatically up to two times. Conversation history is resent with subsequent requests.

### Simple DFS

`Simple DFS (policy)` computes a deterministic route through the generated maze and converts that route into the same left, right, and forward actions used by model navigators. It does not make network requests or use the live conversation panel.

### Manual Mode

Switch to Manual Mode to hide model-specific controls and navigate with the on-screen buttons or these keys:

| Action       | Keys               |
| ------------ | ------------------ |
| Move forward | `W` or `Up`    |
| Turn left    | `A` or `Left`  |
| Turn right   | `D` or `Right` |

## Project Structure

```text
main.py                    CLI entry point and settings integration
settings.json              OpenAI settings and CLI defaults
maze_ollama/
  agent.py                 Ollama navigator, prompts, history, and action parsing
  conversation.py          Tkinter live-conversation widgets
  dfs.py                   Deterministic DFS navigator
  gui.py                   Application state, controls, animation, and orchestration
  maze.py                  Maze generation and movement rules
  models.py                Ollama model discovery and filtering
  ollama.py                Local Ollama availability and startup
  openai.py                OpenAI-compatible navigator
  renderer3d.py            First-person ray-cast renderer
  settings.py              Settings loading and default merging
  streaming.py             Ollama streaming-response reader
tests/                      Standard-library unittest suite
```

The GUI coordinates navigators through a shared interface: `build_prompt`, `prepare_generation`, `decide`, and `stop_generation`. Provider-specific behavior remains in its own module, while maze generation and rendering are independent of the selected navigator.

## Testing

Run the complete unit-test suite:

```powershell
python -m unittest discover -s tests -v
```

Run a fast syntax and import compilation check:

```powershell
python -m compileall -q main.py maze_ollama tests
```

The tests cover action parsing and history, streamed Ollama responses, OpenAI request construction, DFS route completion, settings merging, conversation scrolling, pause-message reuse, maze observations, and first-person marker projection.

## Notes and Limitations

- The randomized generator creates a perfect maze, so every generated cell has exactly one simple route to every other cell.
- Language models act only on the observations and conversation history supplied to them; they do not receive the complete maze topology.
- `Simple DFS (policy)` is an intentionally deterministic baseline and has direct access to the generated maze.
- OpenAI-compatible servers must support the Chat Completions endpoint and the JSON Schema response format used by the client.

## License

This project is available under the [MIT License](LICENSE).
