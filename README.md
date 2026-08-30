s

# AI Maze

AI Maze is a Tkinter maze visualizer that can be controlled by a local Ollama model, an OpenAI-compatible Chat Completions API, Anthropic's Messages API, a deterministic depth-first search solver, or the keyboard.

The interface provides a centered bird's-eye view, an animated first-person player view, run controls, collision and action counters, and a live conversation panel for language-model navigators. The conversation panel is hidden for the DFS solver and in manual mode.

## Features

- Randomized perfect-maze generation with configurable dimensions and seed.
- Ollama model discovery with embedding models filtered out and each controller marked `(local)`.
- OpenAI-compatible model support using JSON Schema structured output and marked `(online)`.
- Anthropic model support using a forced action tool; selected through `online_model.model_provider` and shown as `(online)`.
- An offline `Simple DFS (policy)` navigator that requires no model service or API key.
- Automatic, single-step, and manual navigation modes.
- `W/A/D` and arrow-key controls in manual mode.
- Animated movement, turning, and wall collisions in both views.
- Full conversation history, a three-line scrollable model-thinking display, output repair, and retry feedback for language models.
- Pause and continue support. Continuing a cancelled request reuses its latest system message instead of adding a duplicate conversation bubble.

## Requirements

- Python 3.10 or newer.
- Tkinter, normally included with standard Windows Python installations.
- Optional: [Ollama](https://ollama.com/) and at least one downloaded chat model.
- Optional: an OpenAI-compatible or Anthropic API key.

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

At startup, the application attempts to connect to the configured Ollama host and starts the local Ollama service when necessary. Available text models are added to the navigator selector. If Ollama is unavailable, the application still opens with DFS and the OpenAI-compatible or Anthropic provider selected by`online_model.model_provider`.

### Hosted Model API

Edit `settings.json` and select `openai` or `anthropic` with `online_model.model_provider`. The remaining hosted-model fields are kept in the same `online_model` object and shared by both providers.

```json
{
  "online_model": {
    "model_provider": "openai",
    "model_name": "gpt-4.1-mini",
    "api_key": "PLACE_YOUR_API_KEY_HERE",
    "base_url": "https://api.openai.com/v1"
  },
  "cli_defaults": {
    "width": 8,
    "height": 8,
    "seed": 7,
    "host": "http://localhost:11434",
    "max_steps": 100,
    "context_size": 4096,
    "thinking_timeout_seconds": 600
  }
}
```

Select `<model_name> (online)` in the navigator list after starting the application. With `online_model.model_provider` set to `openai`, the application calls `<base_url>/chat/completions` and requests one maze action using a strict JSON Schema response format.

**NOTICE:**

- **Do not commit a real API key;**
- **The configured key value is not exposed in `--help` output;**
- **`--model-provider`, `--model-name`, `--api-key`, and `--base-url` can override the configured provider settings.**

## Configuration and CLI Options

Values in `settings.json` provide the application defaults. Explicit command-line arguments take precedence.

| Option               | Purpose                                           | Shipped default               |
| -------------------- | ------------------------------------------------- | ----------------------------- |
| `--width`          | Maze width in cells                               | `8`                         |
| `--height`         | Maze height in cells                              | `8`                         |
| `--seed`           | Maze generation seed                              | `8`                         |
| `--host`           | Ollama service URL                                | `http://localhost:11434`    |
| `--max-steps`      | Maximum actions in one run                        | `100`                       |
| `--context-size`   | Ollama context-window size                        | `4096`                      |
| `--thinking-timeout` | Maximum Ollama thinking time in seconds         | `600`                       |
| `--model-provider` | Hosted API provider (`openai` or `anthropic`) | `openai`                    |
| `--model-name`     | Hosted model name                                 | `gpt-4.1-mini`              |
| `--api-key`        | Hosted model API key                              | Loaded from`settings.json`  |
| `--base-url`       | Hosted model API base URL                         | `https://api.openai.com/v1` |

Example:

```powershell
python main.py --width 12 --height 10 --seed 42 --max-steps 200
```

## Navigation Modes

### Auto Mode

Auto Mode supports continuous running, pause/continue, and single-step execution. It contains three navigator submodes: Local Model, Online Model, and Simple DFS Policy.

The Local Model and Online Model submodes receive observations containing:

- The initial position and heading.
- The distance to the wall directly ahead.
- Visible start or goal landmarks directly ahead.
- Immediate left and right wall states.
- Left and right wall states for every reachable cell in the forward corridor.
- Collision feedback and model-output correction messages when applicable.

The model must return exactly one action:

1. `left` rotates the player 90 degrees left:

```json
{"action": "left"}
```

2. `right` rotates the player 90 degrees right:

```json
{"action": "right"}
```

3. `forward` moves the player exactly one cell forward:

```json
{"action": "forward"}
```

**NOTICE:**

- **Common formatting mistakes are repaired when possible;**
- **Invalid output is displayed and retried automatically up to 2 times;**
- **Conversation history is resent with subsequent requests.**

#### A. Local Model

The Local Model submode uses a model discovered from the configured Ollama service. Local navigators are marked with the `(local)` suffix and show their observations and actions in the live conversation panel.

![Local Ollama model navigating the maze](assets/local_model.png)

#### B. Online Model

The Online Model submode uses the OpenAI-compatible or Anthropic provider configured in `online_model`. Online navigators are marked with the `(online)` suffix and use the same live conversation interface as local models.

![Online model navigating the maze with live conversation](assets/online_model.png)

#### C. Policy

The Policy(simple DFS) submode computes a deterministic route through the generated maze and converts that route into the same left, right, and forward actions used by model navigators. It does not make network requests or use the live conversation panel.

![Simple DFS policy at the maze goal](assets/policy.png)

### Manual Mode

Switch to Manual Mode to hide model-specific controls and navigate with the on-screen buttons or these keys:

| Action       | Keys               |
| ------------ | ------------------ |
| Move forward | `W` or `Up`    |
| Turn left    | `A` or `Left`  |
| Turn right   | `D` or `Right` |

![Manual mode with keyboard and on-screen controls](assets/manual.png)

## Project Structure

```text
AI Maze/
├── main.py                    # Entry point
├── settings.json              # Runtime settings
├── requirements.txt           # Dependencies
├── README.md                  # Project guide
├── LICENSE                    # MIT license
├── assets/                    # Screenshots
│   ├── local_model.png        # Local mode
│   ├── online_model.png       # Online mode
│   ├── policy.png             # DFS mode
│   └── manual.png             # Manual mode
├── maze_ollama/               # Application package
│   ├── __init__.py            # Package marker
│   ├── agent.py               # Ollama navigator
│   ├── anthropic.py           # Anthropic navigator
│   ├── conversation.py        # Conversation UI
│   ├── dfs.py                 # DFS navigator
│   ├── gui.py                 # App controller
│   ├── maze.py                # Maze rules
│   ├── models.py              # Model discovery
│   ├── ollama.py              # Ollama startup
│   ├── openai.py              # OpenAI navigator
│   ├── renderer3d.py          # First-person renderer
│   ├── settings.py            # Settings loader
│   └── streaming.py           # Stream parser
└── tests/                     # Unit tests
    ├── test_agent.py          # Agent tests
    ├── test_anthropic.py      # Anthropic tests
    ├── test_conversation.py   # Conversation tests
    ├── test_dfs.py            # DFS tests
    ├── test_gui.py            # GUI logic tests
    ├── test_openai.py         # OpenAI tests
    ├── test_renderer3d.py     # Renderer tests
    ├── test_settings.py       # Settings tests
    └── test_streaming.py      # Streaming tests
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

The tests cover action parsing and history, streamed Ollama responses, OpenAI and Anthropic request construction, DFS route completion, settings merging, conversation scrolling, pause-message reuse, maze observations, and first-person marker projection.

## Notes and Limitations

- The randomized generator creates a perfect maze, so every generated cell has exactly one simple route to every other cell.
- Language models act only on the observations and conversation history supplied to them; they do not receive the complete maze topology.
- `Simple DFS (policy)` is an intentionally deterministic baseline and has direct access to the generated maze.
- OpenAI-compatible servers must support the Chat Completions endpoint and the JSON Schema response format used by the client.

## License

This project is available under the [MIT License](LICENSE).
