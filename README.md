# OmniAI ⚡

**OmniAI** is a zero-dependency, multi-provider autonomous AI agent with both a **modern streaming Web UI** and an **interactive CLI**, built on Python 3.9+.

It can inspect and edit files, run Python and shell commands, search the web, manage persistent tasks, remember facts across sessions in SQLite, and load custom Python plugins automatically.

---

## Features

- **Multi-Provider LLM Router**:
  - **Google Gemini** (`GEMINI_API_KEY`)
  - **OpenAI & OpenAI-Compatible** (`OPENAI_API_KEY` + `OPENAI_BASE_URL` for OpenRouter, Groq, Together, LM Studio)
  - **Anthropic Claude** (`ANTHROPIC_API_KEY`)
  - **Local Ollama** (`OLLAMA_BASE_URL`, offline & free)
  - **Built-in Demo Mode**: works out of the box before you add any API key
- **Web UI + Streaming SSE**:
  - Real-time tool call cards, session history, provider/model switcher, Safe Mode toggle, Memory manager, and Task tracker
- **Interactive & One-Shot CLI**:
  - Full REPL with `/tools`, `/memory`, `/tasks`, `/provider`, `/model`, `/safe`, `/sessions`
- **Built-in Tool Suite**:
  - **Filesystem**: `read_file`, `write_file`, `edit_file`, `list_directory`, `search_files`
  - **Execution**: `run_shell`, `run_python`
  - **Web**: `web_search`, `fetch_webpage`
  - **Memory & Tasks**: `save_memory`, `search_memory`, `list_memories`, `delete_memory`, `manage_tasks`
  - **System**: `get_system_info`, `list_available_tools`
- **Plugin Extensibility**:
  - Drop any `.py` file into `plugins/` with a `register(registry)` function (see [plugins/example_calculator.py](plugins/example_calculator.py)).
- **Safe Mode**:
  - Confirms dangerous operations in CLI and confines file access to the active workspace directory.

---

## Quick Start

### 1. Run the Web UI

On Windows, double-click **`run.bat`** or run:

```powershell
python -m omniai --web
```

Then open **http://127.0.0.1:8080** in your browser and click **Settings** to add your API key (or use Ollama / Demo Mode).

### 2. Run the CLI

```powershell
# Interactive chat
python -m omniai

# One-shot command
python -m omniai "list files in workspace"
```

### 3. Configure via `.env` (Optional)

Copy `.env.example` to `.env` and fill in your preferred provider key:

```env
GEMINI_API_KEY=your_key_here
```

---

## Running Tests

```powershell
python -m unittest discover -s tests -v
```

---

## Project Structure

```text
omniai/
├── omniai/
│   ├── agent.py          # Autonomous ReAct / tool-calling loop
│   ├── cli.py            # Interactive CLI & argument parser
│   ├── config.py         # .env & runtime settings loader
│   ├── memory.py         # SQLite sessions, messages, memories, tasks
│   ├── providers.py      # Gemini, OpenAI, Anthropic, Ollama, Demo router
│   ├── tools/            # Filesystem, execution, web, memory, system tools
│   └── web/              # HTTP + SSE server and dark-mode frontend
├── plugins/              # Drop-in custom Python tool plugins
├── tests/                # Automated unit & integration tests
├── .env.example
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── run.bat
```

---

## Upload to GitHub

1. Create a new repository on [GitHub](https://github.com/new) (for example, `omniai`).
2. Either upload the files inside `omniai/` directly in the browser (**uploading an existing file**), **or** install Git and push from PowerShell:

```powershell
winget install Git.Git
git init
git config user.email "mhdxdev@gmail.com"
git add .
git commit -m "Initial commit: OmniAI autonomous agent"
git branch -M main
git remote add origin https://github.com/<your-username>/omniai.git
git push -u origin main
```

---

## License

MIT — see [LICENSE](LICENSE).
