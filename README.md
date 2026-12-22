# nano-claude-code

[![CI](https://github.com/jason-te-sde/nano-claude-code/actions/workflows/ci.yml/badge.svg)](https://github.com/jason-te-sde/nano-claude-code/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A terminal coding agent that works with Anthropic, OpenAI-compatible and local models.

nano-claude-code runs a loop with file tools, permission modes and a REPL, the same shape as Claude Code. Each job in a session can use its own model, so reading a codebase can go to a cheap or local model while a strong one writes the change. It is an independent project: [NOTICE](NOTICE) says what "Claude" in its name does and does not mean.

Status: pre-release, version `0.1.0.dev0`. Next: the `Bash` and `Git` tools, which complete v0.1.

## Features

- Tools: `Read`, `Edit`, `Write`, `Glob`, `Grep`, `TodoWrite`, and `Task`, which starts a read-only `explore` sub-agent.
- Providers: the Anthropic API, any OpenAI-compatible endpoint (OpenAI, OpenRouter, Groq, DeepSeek, Together, Azure, vLLM, LM Studio, llama.cpp) and Ollama. A model without native tool calls gets the tools in its prompt.
- Roles: one model for the conversation, another for exploration, another for compaction.
- Four permission modes, a sandbox that judges a path by where it resolves, and a credentials rule for files such as `.env`, `*.pem` and SSH keys.
- MCP servers over stdio. Each tool's definition is pinned, and a tool whose definition changed asks before it runs.
- Compaction, stored sessions and cost per role (`/cost`).

## Install

```bash
pipx install git+https://github.com/jason-te-sde/nano-claude-code.git
ncc init
ncc
```

Python 3.11 or newer, on macOS or Linux. Windows is not supported. There is no package on PyPI yet; that release is planned for v0.4. Check an install with:

```bash
ncc --version
```

`ncc init` asks which provider you use (Anthropic, OpenAI, OpenRouter or a local Ollama server), takes your key, and writes `~/.nanoclaude/config.toml`. It writes the file first and checks the key afterwards with one small request. The key itself is never saved: the file names the environment variable that holds it.

## Permission modes

| Mode | Behaviour |
| --- | --- |
| `default` | Reads run on their own; anything that changes a file asks first |
| `plan` | Every write is refused |
| `accept-edits` | `Edit` and `Write` apply without asking |
| `bypass` | Nothing asks, except about an MCP tool whose definition changed. Needs `--dangerously-skip-permissions` |

The sandbox, the protected directories, the credentials rule and your own `deny` rules are checked first, in every mode. Only `--allow-secrets` lifts the credentials rule. The [guide](docs/guide.md#safety) has the tool table and every defence.

## Documentation

- [Guide](docs/guide.md): roles, MCP servers, safety, configuration files, what v0.1 does not do
- [Configuration reference](docs/configuration.md): every key, flag, slash command and exit code
- [Architecture](docs/architecture.md)
- [Testing](docs/testing.md), with the figures `scripts/measure.py` produces
- [Design notes](docs/design/0001-scope.md)
- [Security](SECURITY.md), [contributing](CONTRIBUTING.md), [changelog](CHANGELOG.md), [releasing](RELEASING.md)

## Limitations

- No `Bash` or `Git` tool yet, so the agent cannot run commands or tests.
- No checkpoints or rewind. Undo an edit with git; every write is confirmed first.
- No hooks and no post-edit verification.
- MCP covers tools over stdio only: no HTTP transport, resources or prompts.
- No model compatibility table yet, so nothing here says which models do well.

The full list, with the reason for each item, is in the [guide](docs/guide.md#what-v01-does-not-do).

## License

MIT. See [LICENSE](LICENSE), and [NOTICE](NOTICE) for the trademark and affiliation statement.
