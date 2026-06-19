# MCP Agent Platform

Gradio UI for configuring MCP servers and running a harness-integrated tool-calling AI agent.

## Features

- **Harness runtime**: session persistence, ask/agent policy modes, trace logging, verification
- **MCP Settings tab**: preset servers + custom stdio/HTTP (with headers/env)
- **Agent Chat tab**: Ollama tool-calling + `search_web` (Tavily) + MCP tools
- **Session management**: resume conversations across restarts (`sessions/<id>/`)
- **GitHub MCP**: official remote server with PAT auth and toolset selection
- **Persistent config**: `mcp_config.json`
- **Eval suite**: `python -m agent_platform.evals.run --all`

## Quick Start

```bash
cd /Volumes/T7_SSD/AI_Agent_Running
source .venv/bin/activate
pip install -e .

cp .env.example .env
# Required: Ollama running with qwen2.5-coder:7b
# Optional: TAVILY_API_KEY, GITHUB_PAT

python main.py
```

Open http://localhost:7860

## GitHub MCP Setup

1. Create a **fine-grained PAT** at [GitHub token settings](https://github.com/settings/tokens?type=beta)
2. Repository access: start with **Public repositories (read-only)**
3. Add to `.env`:
   ```env
   GITHUB_PAT=github_pat_xxxx...
   ```
4. In **MCP Settings**: enable **github** preset → **Save Preset Toggles** → **Reload**
5. Choose toolset (default: `repos_readonly`) → **Apply GitHub toolset URL**
6. **Test server: github** — should list tools like `get_file_contents`, `list_branches`

### GitHub toolset URLs (UI dropdown)

| Key | URL |
|-----|-----|
| `repos_readonly` | `.../mcp/x/repos/readonly` |
| `repos_issues_readonly` | `.../mcp/x/issues/readonly` |
| `repos_prs_readonly` | `.../mcp/x/pull_requests/readonly` |
| `default_readonly` | `.../mcp/readonly` |

Docs: [github/github-mcp-server](https://github.com/github/github-mcp-server)

## Default MCP Servers

| Server | Type | Notes |
|--------|------|-------|
| `filesystem` | stdio | Official MCP filesystem (read/write, project-scoped via npx) |
| `deepwiki` | HTTP | Public repo wiki/docs (no token) |
| `github` | HTTP | Official GitHub API (**requires GITHUB_PAT**) |
| `research` / `calendar` / `image` | stdio | Optional; need Deep_Agentic_AI_Tool |

## Environment (`.env`)

- `USE_OLLAMA=true` + `OLLAMA_MODEL=qwen2.5-coder:7b` — primary LLM (tool calling)
- `TAVILY_API_KEY` — `search_web` tool
- `GITHUB_PAT` — GitHub MCP authentication
- `GITHUB_MCP_URL` — optional override for toolset URL
- `USE_MLX_FALLBACK=true` — MLX when cloud quota exhausted
- `USE_HARNESS=true` — enable harness runtime (session, policy, trace, verify)
- `CONTEXT_WINDOW_TURNS=6` — conversation window for context compaction

## Harness

- **Sessions**: Agent Chat → New Session / Resume from dropdown; data in `sessions/<id>/`
- **Modes**: `ask` (read-only) vs `agent` (read/write)
- **Trace**: Progress & Trace accordion shows `progress.md` and `trace.jsonl`
- **Evals**: `python -m agent_platform.evals.run --all`

## Verify

1. **filesystem**: Test server → tools include `read_text_file`, `write_file`
2. **Built-in file tools**: `patch_file`, `append_lines` (platform-applied, auto-verified)
3. **github** (with PAT): Test server → repo tools listed
4. Agent Chat: append a comment with `append_lines` on a project file
5. Agent Chat: `Get README from gradio-app/gradio` (uses GitHub MCP)
6. Agent Chat: `Who is the US president?` (uses search_web)

## License

MIT
