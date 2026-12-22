# Configuration reference

This describes `main` as it is built. Bash and Git are not built yet, so everything below about them is about what the configuration accepts for when they exist, and says so.

Every TOML example in this document is loaded by the real configuration loader in the test suite, so an example that stops being valid fails the build. An example that shows `allow`, `base_url` or `api_key_env` is always one for the home file, for the reason in the next section.

## Where things live

| What | Where |
| --- | --- |
| Your configuration | `~/.nanoclaude/config.toml` |
| A project's configuration | `.nanoclaude/config.toml` in the project root (the directory `ncc` runs in, or `--root`) |
| Stored sessions and the audit record | `~/.nanoclaude/sessions.db` |
| What `ncc` learned about a model | `~/.nanoclaude/capabilities.json` |
| What you typed at the prompt | `~/.nanoclaude/history` |
| What `ncc` knows of each MCP tool it has seen | `~/.nanoclaude/mcp-pins.json` |
| What each MCP server wrote to its stderr | `~/.nanoclaude/logs/mcp-<name>.log` |
| Your instructions for every project | `~/.nanoclaude/NANO.md` |
| Instructions for one project | `NANO.md` in its root and in each directory above it up to the top of its repository; `CLAUDE.md` is read in a directory that has no `NANO.md` (see [Instruction files](#instruction-files)) |

`NANOCLAUDE_HOME` moves the home. Set it to a directory and `ncc` keeps `.nanoclaude` inside that directory instead of inside your home directory: the configuration, the session store, the history, the capability cache and the global `NANO.md` all move together. It may start with `~`.

What `ncc` creates under `.nanoclaude` is readable by you alone from the moment it exists: the directory is mode 0700, and `sessions.db` with its write-ahead files, `history`, `capabilities.json`, `mcp-pins.json` with its lock file, the logs of the MCP servers and the `config.toml` that `ncc init` writes are 0600. When it opens them, `ncc` narrows the directory, `sessions.db` and its write-ahead files, `history` and `capabilities.json` if an earlier version left them open to others. An existing `config.toml`, whoever wrote it, is never narrowed. It holds no model key (a model entry names the environment variable that holds its key, and an `api_key` in a file is refused), so leaving it as it is exposes your settings. The one credential it can hold is the `env` of an MCP server, as plain text, because that is how a server is given one: make a file that has such a value readable by you alone. A `base_url` is checked only for starting with `http://` or `https://`, so keep a credential out of it.

A key is never read from a file. A model entry names the environment variable that holds its key, and an `api_key` in a file is refused with a message saying so.

## Two files, one trust rule

A project's `.nanoclaude/config.toml` arrives with a repository, so it is untrusted input. It can narrow what `ncc` does and choose among models. It cannot widen anything, and it cannot say where your key goes. A cloned repository must not be able to grant itself permissions or redirect your API key.

| A project file may | A project file may not |
| --- | --- |
| add `deny` rules, and `ask` rules | add `allow` rules |
| choose models and roles that are already defined, and define a model of its own with the `anthropic` or `ollama` adapter | set `base_url` or `api_key_env` on any model; for that reason it cannot define an `openai_compat` model, which needs a `base_url`, though it can select one your home file defines |
| change the `model`, `context_window` or `native_tools` of an alias your home file defines | change the `adapter` of an alias your home file defines |
| lower `max_turns`, `bash_timeout_s` and `output_cap_bytes`, or leave them as they are | raise any of those three above the value in effect |
| set `compact_soft`, `compact_hard` and `keep_recent_turns`, which cap nothing a session may do | define an MCP server in an `mcp` section, which names a command to run; servers belong in your own file |

Each thing on the right is refused with an error that names the file and says where the setting belongs, and nothing is silently ignored. A project's lists add to yours: its `deny` and `ask` rules are appended to the ones in effect, each rule once, and an empty list removes nothing. Your own `deny` rules therefore always apply. When `ncc` is run from your home directory, the project file is your own file and is read once as that.

Everything else about the two files is the same. Tables merge key by key, so a project that wants a tighter turn limit does not have to restate its models.

```toml
# .nanoclaude/config.toml (in the project)
[roles]
explore = "local"

[permissions]
deny = ["Read(**/*.pem)", "Bash(curl:*)"]
ask  = ["Edit(migrations/**)"]

[limits]
max_turns = 20
```

## Models

```toml
# ~/.nanoclaude/config.toml
[models.sonnet]
adapter = "anthropic"
model   = "claude-sonnet-5-5"

[models.opus]
adapter = "anthropic"
model   = "claude-opus-5-5"

[models.haiku]
adapter = "anthropic"
model   = "claude-haiku-5-5"

[models.local]
adapter = "ollama"
model   = "qwen3-coder"

[models.cheap]
adapter     = "openai_compat"
base_url    = "https://openrouter.ai/api/v1"
api_key_env = "OPENROUTER_API_KEY"
model       = "deepseek/deepseek-v4-pro"
```

An alias is a name you choose. Roles and `--model` refer to aliases. At least one model must be defined, in one of the two files.

| Key | Meaning |
| --- | --- |
| `adapter` | Required. One of `anthropic`, `openai_compat`, `ollama`. |
| `model` | Required. The id the provider knows the model by. |
| `base_url` | Where requests go. Required for `openai_compat`; optional for the others (the defaults are `https://api.anthropic.com` and `http://localhost:11434`). Must start with `http://` or `https://`. Home file only. |
| `api_key_env` | The name of the environment variable that holds the key. The default is `ANTHROPIC_API_KEY` for `anthropic` and `OPENAI_API_KEY` for `openai_compat`; `ollama` needs no key. Home file only. |
| `context_window` | The model's window in tokens, a whole number of at least 1. It overrides what `ncc` knows. If it is lower than the model's own window it also caps the length of a reply at a quarter of the window (a smaller window leaves little room for a long reply, and the budget holds the reply's room back); a window that is raised or restated changes nothing else. |
| `native_tools` | `true` or `false`. It overrides whether the model is believed to call tools natively. |

What the adapters mean in practice:

- `anthropic` talks to the Anthropic API, and caches the system prompt and the tool list.
- `openai_compat` talks to anything that speaks the chat-completions format: OpenAI, OpenRouter, Groq, DeepSeek, Together, Azure, vLLM, LM Studio, llama.cpp's server. It always sends a key as a bearer token and will not build a client without one, so a local server that wants none still needs its variable set to something. OpenAI's own hosts get `max_completion_tokens` and every other host `max_tokens`.
- `ollama` talks to a local Ollama server over its native API, so that `/api/show` can say whether the model's template supports tools.

A request sends no temperature, whatever the model: current Claude models and OpenAI's reasoning models refuse any value but the default, and a local server's default is the one its model's authors tuned.

**What a model can do.** `ncc` decides from, in order: a table of models it knows, what it learned about the model on an earlier run, a probe (Ollama only), and then the conservative default: no native tool calls, an 8,192-token window, 2,048 tokens of output. A model that cannot call tools natively is given the tool definitions in its system prompt and writes its calls as text, and the REPL says so when it starts (`⚠ text-tool mode (model lacks native tool calling)`); that works less well, and a model that fails to write a usable call three times in a row ends the prompt with an error naming it. An OpenAI-compatible model that is not in the table is not probed, so it gets the text protocol until you set `native_tools = true` for it, and its window is believed to be 8,192 tokens until you set `context_window`.

**Prices.** `/cost` shows what each role spent, with a price for the Anthropic models in the price book and a dash for any model without one (a local model is free). A dash is not zero. Claude Haiku 5.5 is priced by prompt length. A call whose prompt (its input, cache-read and cache-write tokens) is up to 100,000 tokens costs $0.10 per million input tokens and $0.50 per million output tokens, and a longer one costs $0.50 and $2.50, for every token it uses, the output included, and not only for those past the line. Every other model has one set of prices. The table is dated 2026-10-07, and `/cost` says so when it is more than 90 days old. A row that lacks a price is refused when the table is read, and the error names the model.

## Roles

```toml
# ~/.nanoclaude/config.toml (excerpt)
[roles]
main    = "sonnet"
explore = "local"
plan    = "opus"
verify  = "cheap"
compact = "haiku"
title   = "local"
```

There are six roles: `main`, `explore`, `plan`, `verify`, `compact` and `title`. Each names a model alias. A role that is not set follows `main`, and `main`, if not set, is the first model defined. A role that names a model nobody defined is refused when the file is loaded. When a session starts, `ncc` checks that the key of every role's model is set, the roles that nothing is sent to yet included. If one is not, it stops before any request, with exit code 3, and names the first such role in the order above, its model and the variable that is empty.

In this version three roles are sent requests. `main` answers the conversation. `explore` answers the `explore` sub-agent that the `Task` tool starts (see [Sub-agents](#sub-agents)): the work of searching and reading the project is what a cheaper or a local model is meant for there. `compact` writes the summary when a conversation is compacted, so that a cheaper model there already saves money. `plan`, `verify` and `title` are accepted and checked, and nothing sends them a request. `--model <alias>` replaces `main` for one run, `--role <role>=<alias>` replaces one role and may be given more than once, and `/model <alias>` replaces `main` in a session.

The summary request carries the whole older history to the `compact` model, so a model with a small window can fail to write it. The conversation is then left as it was, and the error names the compact role and says how to route it elsewhere.

## Sub-agents

The `Task` tool starts a sub-agent: a session nested in yours, with a conversation of its own, that sends back one answer. `/agents` lists them. This version has one.

| Sub-agent | Answered by | Tools | What it does |
| --- | --- | --- | --- |
| `explore` | the model of the `explore` role | `Read`, `Glob`, `Grep` | Searches and reads the project and answers the question it was given. It cannot change anything. |

`Task` asks before it runs, like a write does, because it spends model requests, and `allow = ["Task"]` in your own file runs it without asking. A rule may also name the sub-agent, as `Task(explore)`. A call that names a sub-agent that does not exist is refused at once, with the names that do, and nobody is asked about it.

What holds for a sub-agent, whichever it is:

- Its sandbox is yours: the same roots, and none can be wider. It is judged in your permission mode, under your rules, `deny` rules included, and in `bypass` mode it still meets the hard denials.
- It holds the grants you have already given in this session and cannot add one. Nothing is ever asked of you from inside it: a call that would have asked is declined, and the sub-agent is told so.
- It has the tools in the table and no others, so it cannot write, cannot use a tool an MCP server brought and cannot start a sub-agent of its own.
- Its system prompt is fixed, short, and says that it is read-only, answers only what it was asked and ends with a concise conclusion. It does not see your instruction files or the project map, and an `@` in what it is asked is not a mention to inline.
- It is stopped by whichever of three limits it reaches first: 30 requests to its model, 200,000 estimated input tokens summed over those requests (counted at 3.5 characters a token, as the budget counts), and ten minutes. The first two are checked before each request, and one that would go past a limit is not sent; the third cancels a request to the model that is in flight, and a `Glob` or `Grep` that is running finishes first, so the limit is noticed when it returns. The retries that the provider layer makes inside one request, and a compaction inside the sub-agent, do not count toward the 30. What comes back is the last text it wrote, with a line that names the limit. These three are not settings in this version.
- What comes back is one tool result, the sub-agent's final text, cut to `output_cap_bytes` with a note of how many bytes were cut. Nothing else of its conversation is in yours, or stored.
- Its requests are priced at the model of its role and shown under that role in `/cost`.
- Its calls are in the audit record, under the turn of the `Task` call, with that call's id in `parent_call_id`.

Not built: sub-agents defined in `~/.nanoclaude/agents/`, the `plan` and `general` sub-agents, and a sub-agent that starts another. The reasons are in [0017](design/0017-sub-agents.md).

## MCP servers

```toml
# ~/.nanoclaude/config.toml (excerpt)
[mcp.notes]
transport = "stdio"
command   = "/home/you/bin/notes-server"
args      = ["--stdio", "--quiet"]
env       = { NOTES_TOKEN = "write the token here" }
enabled   = true
timeout   = 30

[mcp.scratch]
command = "/home/you/bin/scratch-server"
enabled = false
```

Each `[mcp.<name>]` table is a server that `ncc` starts and takes tools from. They are accepted in your own file only: a project's `.nanoclaude/config.toml` that has an `mcp` section at all is refused, whatever is in it, since each server names a program that is started with your authority.

| Key | Default | Meaning |
| --- | --- | --- |
| `command` | none, required | The program that starts the server: not empty, started directly and not through a shell, in the project root. |
| `args` | none | A list of strings, passed to it as they are. |
| `env` | none | A table of strings, added to the environment the server is given. It is plain text in the file. It may hold a credential, which is how a server is given one, and a file that does should be readable by you alone. |
| `transport` | `"stdio"` | Only `"stdio"`. `"sse"` and `"http"` are refused with "not supported in this version"; the HTTP transports are not built. |
| `enabled` | `true` | `false` keeps the table and does not start the server; `/mcp` lists it as disabled. |
| `timeout` | 30 | The seconds that one request to the server may take, a whole number from 1 to 600. It bounds a tool call and the requests of a start, except `server/discover`, which is waited for five seconds. |

The name of the table is lower-case letters, digits and underscores, starting with a letter or a digit and at most 24 long, with no hyphen: it is part of the name of each tool, `mcp__<name>__<tool>`, which the model writes as an identifier. Any other key is an error, as everywhere else in the file.

**What a server is given.** Its environment is `PATH`, `HOME`, `USER`, `LOGNAME`, `LANG`, `LC_ALL`, `LC_CTYPE`, `TMPDIR` and `TERM` from the environment `ncc` runs in, and then the `env` of its table, which wins. Nothing else of `ncc`'s environment reaches it, so a provider's key does not, unless it is written in `env`. Its stderr is appended to `~/.nanoclaude/logs/mcp-<name>.log`, which keeps the newest megabyte and is never shown to the model.

**When a session starts.** Every server that is enabled is started at the same time, and `ncc` waits for all of them for at most 15 seconds in all. That includes the time to end a server that did not make it in time: starts get the first 10 seconds, a start still going then is cancelled, which ends its server (stdin closed, two seconds, SIGTERM, two seconds, SIGKILL), and a close still going at the end of the 15 is cut short with SIGKILL to the server's process group. A server that fails, whether the program cannot be started or it exits, it speaks no protocol version `ncc` does, its tool list cannot be had or it does not finish in time, is one line on stderr, `warning: MCP server 'notes' failed to start (<reason>) — its tools are not registered`. The session goes on without its tools. More than three warnings about the tools of one server are printed as one line, with their number and the first of them. The pins are written under a lock on a file beside them: if another `ncc` holds it, a server waits for it for up to five seconds, without holding up the others, and then goes on with a warning that its pins were not written. A pins file that cannot be read (not JSON, JSON that the parser cannot follow, not the shape of one, not text) fails every enabled server in the same way, and none is started: a tool that cannot be compared with what you last approved is not registered. Fix the file, or delete it to forget every pin.

**What becomes of the tools.** Each tool a server lists is registered as `mcp__<server>__<tool>`, with each character of the tool's name that is not a letter, a digit or an underscore written as an underscore. A tool is left out, with a warning, when its registry name is more than 64 characters long, when two of a server's tools come to one name, when its description is not text, or when its input schema is not an object, is over 64 KiB or 32 levels deep, or has a `$ref` that does not point inside it. A description has its terminal controls removed and is cut at 2,048 bytes, with `…(truncated)` after it. A name that two servers come to (the tool `b__t` of the server `a`, and the tool `t` of `a__b`) is left out of both, with a warning. A tool that was seen in an earlier session is compared with its pin, and one whose description or schema differs is changed: it asks before every call in this session, in `default`, `accept-edits` and `bypass` mode ([Permissions](#permissions), check 7); `plan` mode refuses it before that, as it refuses every MCP tool. Answering "always" at its question approves the new definition for the next session and does not grant the tool for this one. The tool list is read once, when the session starts, and a change a server announces during the session is ignored.

**Calling a tool.** It asks, as a tool that is not read-only does (`default.ask`), and a rule may name it in full: `allow = ["mcp__notes__search"]`. The confirmation shows the server and then the arguments, one key to a line: each key is cut at 60 characters and each value at 200, with how many characters were cut, a nested value is its kind and size and the start of its JSON, and at most 20 keys are listed; a call with more says how many are not shown, and "always" is not offered for it. What comes back is one tool result: the content as text (an image or a resource is a line that says what was left out), cleaned of terminal controls, scrubbed of credentials, cut to `output_cap_bytes` and wrapped in `<mcp-result server="notes" tool="search">` and `</mcp-result>`, a closing tag inside it written `<\/mcp-result`. A result the server marks as an error is an error. A call that is not answered in the server's `timeout` is cancelled and is an error. The system prompt says that such results are third-party data and not instructions, and says it only when a registered tool is one. A sub-agent is never given one of these tools.

`/mcp` lists the servers with their state, their protocol era (`modern` is the 2026-07-28 protocol, `legacy` one of the three before it) and the number of tools registered, and `/mcp <server>` lists a server's tools with whether each is changed and the first 12 hexadecimal characters of its fingerprint.

Not built: the HTTP transports, resources, prompts, sampling, elicitation, a tool list that changes during a session, and restarting a server that has gone. The reasons are in [0018](design/0018-mcp-client.md).

## Permissions

```toml
# ~/.nanoclaude/config.toml (excerpt)
[permissions]
allow = ["Read", "Grep", "Glob", "Bash(npm test:*)", "Bash(git status)"]
ask   = ["Bash", "Write", "Edit"]
deny  = ["Read(**/.env*)", "Bash(curl:*)", "Edit(migrations/**)"]
```

The defaults are `allow = ["Read", "Grep", "Glob"]`, `ask = ["Bash", "Write", "Edit", "Git", "TodoWrite"]` and no `deny`. A list in your own file replaces the default for that key. A rule may name one of the tools there are, or `Bash` or `Git`, which are reserved for tools this version does not have so that a rule written for them today does not have to be rewritten, or a tool of an MCP server by its exact registry name, `mcp__<server>__<tool>`, written out in full: such a rule takes no subject, and a wildcard over those names (`mcp__github__*`) is refused. Any other tool name is refused when the file is loaded, and the error lists the names there are. Names are case-sensitive, so `read` is refused: a `deny` rule that named no tool would refuse nothing.

**Rules** have three shapes: `Tool`, which matches every call to that tool; `Tool(subject)`, which matches one subject exactly or, for a path, as a glob; and `Tool(prefix:*)`, which matches a subject that begins with the prefix at a word boundary, so `Bash(npm test:*)` covers `npm test -- --watch` and not `npm testify`. The subject is the resolved path for `Read`, `Edit` and `Write`, the pattern for `Glob` and `Grep`, the name of the sub-agent for `Task`, and, when they are built, the command for `Bash` and the subcommand for `Git`. A glob is matched against both the absolute path and the path relative to the sandbox root, each as it is and without its leading slash, in the syntax of a `.gitignore` file. A rule with an empty subject or unbalanced parentheses is refused when the file is loaded.

A `deny` rule compares a path as written and again after case folding and NFC normalization, of the rule and of the path alike, so that every spelling of a file that the file system treats as one is refused: with `Read(secrets/**)` denied, `Secrets/key.txt` is refused too, and so is a name written in NFD where the rule has it in NFC. Folding only adds refusals. `allow` and `ask` rules compare as written, since a looser match would widen what runs without asking.

**A known issue.** Because a glob is also matched against the absolute path without its leading slash, a rule written for a directory of the project can match a directory at the top of the file system. `Read(private/**)` also refuses a file whose resolved path is under `/private/`, and `Write(tmp/**)` in your own file also allows every `Write` in a project whose resolved path is under `/tmp/`. This is to be fixed. Until it is, write a home `allow` rule with the absolute path of the project directory, such as `Write(/home/you/app/tmp/**)`, which names that directory and a project that repeats the path below its root.

**The order of the checks** is fixed, and the first that matches decides. The rule id is what appears in a refusal and in the audit record.

1. `rule.deny` is your own `deny` rule. It refuses in every mode.
2. `secret.path` refuses a path on [the credentials list](#the-credentials-list), unless `--allow-secrets` is given.
3. `sandbox.outside-root` and `sandbox.symlink-escape` refuse a path outside the sandbox, and a write through a symlink that leaves it.
4. `sandbox.protected-path` refuses a write into a `.git` or a `.nanoclaude` directory inside the sandbox, in every mode. Git runs what `.git/config` and `.git/hooks` name, and `ncc` reads its configuration, capability cache and session store from `.nanoclaude`, so a write there is a way for a call to run something that no confirmation described. A `.git` that is a file, as in a worktree, counts, and so does a spelling that case folding or normalization makes the same; `.github` and `.gitignore` do not. Reads are not refused.
5. `bash.dangerous` and `bash.unparseable` refuse a command the danger classifier blocks or cannot read.
6. `mode.plan-read-only` refuses any write in `plan` mode.
7. `mcp.changed` asks about a tool of an MCP server whose description or input schema is not what you last approved, whatever your `allow` rules and grants say, and in `bypass` mode too. Checks 1 to 6 come first, so `plan` mode, which refuses every MCP tool as a write, and a `deny` rule refuse it before it can ask.
8. `mode.bypass` allows everything left, in `bypass` mode.
9. `mode.accept-edits` allows `Edit` and `Write`, in `accept-edits` mode.
10. `rule.allow` allows what your `allow` rule names.
11. `grant.session` allows a tool you answered "always" to, for the rest of the session.
12. `tool.read-only` allows `Read`, `Grep`, `Glob` and `TodoWrite`.
13. `rule.ask` asks about what your `ask` rule names.
14. `default.ask` asks about everything else.

The first six are the hard denials: no mode, rule or grant gets past them. The seventh is not a denial and is not skipped either: it asks. It follows from the order that an `ask` rule has no effect on a tool that is allowed without asking, and that an `allow` rule cannot open a credentials file. To keep something from being read, use `deny`. A `Read` `deny` rule also keeps a file out of what `Grep` returns, out of an `@` mention, out of the project map and out of the instruction files, since each asks the policy whether a `Read` of the file would be refused. `Glob` asks it nothing, and still lists the names of such files.

**Modes.** `default` asks before changing anything. `plan` refuses every write, so the model can read and reason and not change. `accept-edits` applies `Edit` and `Write` without asking and still asks about anything else. `bypass` asks about nothing but a tool of an MCP server whose definition changed (`mcp.changed`), and is reached only with `--dangerously-skip-permissions`; it does not turn off the hard denials, so the sandbox, protected paths, credentials paths, dangerous commands and your `deny` rules are enforced in it. `--mode` takes `default`, `plan` or `accept-edits`. It does not take `bypass`: `--mode bypass` is refused, with the flag beside it or without, and the error names the flag that turns it on. The flag together with any `--mode` is refused too, and no configuration file can select it. `/mode` switches among the first three and refuses `bypass`.

**Confirmations.** A call that needs confirming is shown (an `Edit` as a diff, a `Write` as a diff or the first lines and the size) and the prompt is `[y]es / [n]o / [a]lways`. "Always" grants the tool, not the command, for the rest of the session, and is kept in memory only. A call to an MCP tool shows the server and its arguments key by key (see [MCP servers](#mcp-servers)), and a changed tool says that its definition has changed, and what "always" means for it. A call whose arguments are not all shown is not offered "always": answering it is refused, and the question is asked again. A call declined tells the model not to try another way to do the same thing.

Under `-p` nobody can answer, so every call that would have asked is declined, and each is one line on stderr naming the rule that asked, `default.ask`, `rule.ask` or `mcp.changed`: `ncc: declined (default.ask) Write src/x.py — pass --mode accept-edits to let -p edit files`. A path inside the project is shown relative to it, and control characters in a subject are spelled out. What follows the dash is what would let `-p` do it: `--mode accept-edits` for a file edit, or the tool's name in `allow` in your own configuration. For `mcp.changed` no rule helps, and the line says so: the definition of the tool has to be approved in a session where you can be asked. The exit code is what it would have been. A call the policy refuses outright is not reported there: nobody was to be asked, and the model receives the refusal, with its rule id, as the tool's result.

**The sandbox** is the project root and each `--add-dir`. A path is judged by where it resolves to, symlinks followed, and a write also checks that its parent directory resolves inside. `Grep`, `Glob`, `@` mentions and the project map do not follow a symlink that leads out of it. A root given with `~` or relative to where `ncc` was run is made absolute first. An empty value is an error, never the current directory. Without `--root` the root is the directory `ncc` was run in, and `ncc` refuses to start, with exit code 2 and before it opens anything, when that is `/`, a home directory (yours, or the one `NANOCLAUDE_HOME` names) or a directory that contains one, since the session store, the shell's startup files and every other project would be in reach. `--root` names such a directory and says it was meant; `--add-dir` does not.

### The credentials list

A path that matches one of these, in any directory, is a credentials file. Each is a glob in the syntax of a `.gitignore` file:

```
.env
.env.*
.env-*
.env_*
*.env
.envrc
*.pem
*.key
id_rsa
id_dsa
id_ecdsa
id_ed25519
credentials
credentials.*
secrets.*
.aws/**
.ssh/**
.gnupg/**
.docker/config.json
.kube/config
.netrc
.npmrc
.pypirc
.git-credentials
.pgpass
.htpasswd
.vault-token
.my.cnf
*.p12
*.pfx
*.jks
*.keystore
*.tfstate
*.tfstate.backup
*.tfvars
```

It is compared as the other refusals are, as written and after case folding, so `.ENV` is refused as `.env` is. Public certificates (`*.crt`) and public keys (`id_*.pub`) are not on it. A credential in a file with another name is read like any other file, and what is in it is scrubbed by shape ([0012](design/0012-redaction-before-transcript.md)).

## Limits

```toml
# ~/.nanoclaude/config.toml (excerpt)
[limits]
max_turns         = 40
compact_soft      = 0.70
compact_hard      = 0.85
keep_recent_turns = 3
```

| Key | Default | Meaning |
| --- | --- | --- |
| `max_turns` | 40 | The most model round trips one prompt may take, a whole number of at least 1. A prompt that needs more stops with a message saying how to go on; the next prompt gets the whole count again. `--max-turns` overrides it. |
| `bash_timeout_s` | 120 | Seconds a shell command may run, above 0. Reserved for the shell tool, which this version does not have: it is checked when the file is loaded and nothing reads it, so changing it changes nothing. |
| `output_cap_bytes` | 100000 | The most bytes of a sub-agent's answer, or of one result of a tool of an MCP server, that come back to the conversation, a whole number of at least 1: the rest is cut, and the result says how many bytes were. It is meant as well for the most output of a command kept, which is Reserved for the shell tool in the same way as `bash_timeout_s`. |
| `compact_soft` | 0.7 | The share of the room for a conversation at which old tool results are shrunk to one line each. Above 0, at most 1. |
| `compact_hard` | 0.85 | The share at which everything older than the recent turns is replaced by a summary. |
| `keep_recent_turns` | 3 | How many recent turns a summary leaves as they were, at least 1. A model whose window is under 32,000 tokens keeps at most 2. |

The room for a conversation is the model's window, less the longest reply it may write, less a tenth of the window. If the system prompt and the tool definitions alone do not fit, compaction cannot help, and `ncc` says so with exit code 3. `compact_soft`, `compact_hard` and `keep_recent_turns` are the limits a project file may set freely, since they cap nothing a session may do. They do change when a summary is asked for, and so what the `compact` role costs.

## The `[ui]` section

`theme` (`auto`, `light` or `dark`) and `diff_style` (`unified`) are reserved. They are checked when the file is loaded and nothing reads them in this version. `NO_COLOR` in the environment, or `--no-color`, turns colour off.

## Environment variables

| Variable | Effect |
| --- | --- |
| `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` | The default key variables of the `anthropic` and `openai_compat` adapters. A model entry can name any other with `api_key_env`. |
| `NANOCLAUDE_HOME` | Where `.nanoclaude` is kept, in place of your home directory. |
| `NANOCLAUDE_EDITING_MODE` | `vi` (or `vim`) gives vi keys at the prompt; anything else is emacs keys. |
| `NO_COLOR` | Any non-empty value turns colour off. |

## The command line

| Invocation | Does |
| --- | --- |
| `ncc` | Starts the interactive REPL. |
| `ncc init` | Chooses a provider, takes a key, writes the configuration. |
| `ncc -p "<prompt>"` | Runs one prompt and exits. |

| Flag | Meaning |
| --- | --- |
| `-p`, `--print PROMPT` | Run once and exit. |
| `--output-format text\|json` | With `-p`: the model's words, or one JSON object. |
| `--root DIR` | The project directory, in place of the current one. Without it, a current directory that is `/`, a home directory or a directory that holds one is refused. |
| `--model ALIAS` | The model for the `main` role, for this run. |
| `--role ROLE=ALIAS` | The model for one role. May be repeated. |
| `--mode default\|plan\|accept-edits` | The permission mode. |
| `--add-dir DIR` | Add a directory to the sandbox. May be repeated. |
| `--max-turns N` | The turn limit for each prompt. |
| `-c`, `--continue` | Take up the latest session started in this directory. |
| `-r`, `--resume ID` | Take up a session by its id. |
| `--allow-secrets` | Read credentials files, and do not redact. Prints a warning. |
| `--dangerously-skip-permissions` | Never ask. The hard denials stay. Prints a warning. |
| `--no-color` | No colour. |
| `--version` | Print the version. |

Flags are spelled out in full; an abbreviation is not accepted. `ncc init` takes no flag but `--no-color`, and needs a terminal. `--continue` and `--resume` together are refused. A session can only be taken up from the directory it was started in, and `ncc` says which directory to run from when it was not. A `--continue` with nothing started here is an error and does not start a new session.

**Streams.** In text mode stdout carries the model's reply exactly as written and nothing else, except that on a terminal its control sequences are removed and a character that cannot be written as UTF-8 becomes `?`, with a newline added only if it had none. Everything that went wrong is one line on stderr in the form `error: <what happened> — <what to do>`. A call that `-p` declined is a line that starts `ncc: declined`, which is not an error (see Confirmations). With no `-p` and no terminal, `ncc` says so and exits with code 2 and does nothing.

**JSON.** `--output-format json` prints exactly one object to stdout on every exit, a failure included. Its keys are `session_id`, `result`, `stop_reason`, `turns`, `usage` (`input_tokens`, `output_tokens`, `cache_read_tokens`), `cost_usd`, `is_error`, `error` and `exit_code`. `cost_usd` is `null` when any model used has no price, never `0`. `stop_reason` is one of `completed`, `turn_limit`, `refusal`, `max_tokens`, `model_unsuitable`, `cut_off` and `error`. For a run that finished its task, `error` is `null` and `is_error` is false. Every other run (one that stopped before the task was done, a reply cut off, a failure) has `is_error` true and, in `error`, the line that went to stderr without its `error: ` prefix. `exit_code` is the exit code of the process, whichever it is. A run that failed before it had a session has a null `session_id` and nothing spent, and one that failed later has what it spent so far. Exit code 130 has its object too. `--help` and `--version` print text whatever the format, and a closed stdout (141) is not written to. A usage error found before the arguments could be read is answered in JSON only when the arguments, as typed, say `--output-format json`; otherwise it is the line on stderr alone.

**Exit codes.**

| Code | Meaning |
| --- | --- |
| `0` | The prompt finished, or the REPL was left normally. |
| `1` | The prompt stopped before the task was done (the turn limit, a refusal, a reply cut at the model's output limit, a model that could not write a tool call), or something failed that is neither the configuration nor the provider: the session store could not be opened or is busy, another process changed the session, a bug. |
| `2` | `ncc` was used wrongly: a bad flag, no prompt and no terminal, a session that is not in the store, a current directory that is too wide to be a root. |
| `3` | The configuration is missing or wrong, including a missing or rejected API key (for any role's model, found when the session starts), or the model's window is too small for the prompt. |
| `4` | The provider failed: the network, a server error after the retries, a rejected request, or a reply that was cut off midway. What arrived of a cut-off reply is kept and printed. |
| `130` | Interrupted with Ctrl+C. In text mode nothing is written to stdout; with `--output-format json` stdout holds the one object. |
| `141` | Whoever was reading the output closed it, as `ncc ... \| head -1` does. Not an error; the shell's own number for it. |
| `129` | Stopped by SIGHUP, as when the terminal closes. The session is closed first, with every MCP server, as for Ctrl+C. In text mode nothing is written to stdout; with `--output-format json` stdout holds the one object. A SIGHUP that the process was started ignoring (`nohup`) is not taken over. |
| `143` | Stopped by SIGTERM, the same way. |

## Slash commands

| Command | Does |
| --- | --- |
| `/help` | Lists the commands. |
| `/clear` | Starts a fresh conversation. The old one stays in the session archive; it is not deleted. |
| `/compact [what to keep]` | Summarises the older conversation now. Words after it say what to keep. |
| `/status` | The model for each role, the mode, the sandbox, the number of tools, the session id, turns used against the limit, and how full the context is. |
| `/cost` | Tokens and money this run, by role. A resumed session shows only what this run spent. |
| `/model [alias]` | Lists the models, or switches the `main` role. |
| `/mode [mode]` | Shows the mode, or switches among `default`, `plan` and `accept-edits`. `bypass` is refused. |
| `/tools` | Lists the tools and marks those that cannot change anything. |
| `/agents` | Lists the sub-agents the `Task` tool can start, each with what it does and the model its role is routed to. In this version there is one, `explore`. |
| `/mcp [server]` | Lists the MCP servers, each with its state (`running`, `failed` with the reason, or `disabled`), its protocol era and how many tools it has registered. With a server's name it lists that server's tools, each with whether it is changed and the first 12 hexadecimal characters of its fingerprint. |
| `/resume` | Says to restart with `ncc --resume <id>`. |
| `/export [file]` | Writes the conversation as markdown. It never overwrites a file; the default name is `session-<id>.md` in the project, and the file is readable by you alone. Tool results are cut at 2,000 characters and the model's private reasoning is left out. |
| `/init` | Says to run `ncc init`. |
| `/exit` | Leaves. Ctrl+D does the same. |

## The prompt

Enter sends a line. A second line is started with Esc then Enter (with emacs keys), or by ending a line with a backslash. Completion offers the slash commands at the start of a line, and after `@` the files in the project; a file named with `@` is inlined into the prompt, up to 100,000 bytes and scrubbed first, unless it is outside the project or the policy would refuse a `Read` of it (a credentials file, or a file that a `Read` `deny` rule covers). A refused mention stays in the prompt, with a line after it saying it was not inlined and which rule refused it. Ctrl+C cancels what is running and keeps the session; two within a second leave. History is kept between sessions in `~/.nanoclaude/history`.

## Instruction files

`NANO.md` holds instructions for the model. `CLAUDE.md` is read in a directory that has no `NANO.md`, so a project that has one under that name needs no copy. They go into the system prompt of every request, in this order, so that the file nearest the project root is last:

1. The global file, `NANO.md` in `~/.nanoclaude`.
2. The project's files, from the top level of the repository down to the project root: the top level first, then each directory below it, then the root itself. A project root that is in no repository, or in one that git cannot be asked about, has only its own file.

The project root is the directory `ncc` runs in, or `--root`. Files are read at every request, so an edit takes effect at the next prompt. Every file has to pass each of these, and one that fails any is skipped without a word:

- **Contained.** Its real path, symlinks followed, is inside its boundary: the top level of the repository for the directories above the project root, the project root for the root itself, `~/.nanoclaude` for the global file. A `NANO.md` that links to `~/.ssh/id_rsa` is skipped.
- **A regular file.** A named pipe or a device is skipped.
- **Allowed to be read.** The policy would let `Read` show it: no `Read` `deny` rule covers it, and it is not a credentials file under another name, as a `NANO.md` that links to `.env` is. The global file is yours, and is not asked this unless the sandbox contains it.
- **Scrubbed.** Its text goes through the scrubber that every tool result goes through, before it is cut, so that a credential which straddles the cut is not left as a fragment.
- **Capped.** A file is cut at 32,000 bytes, with a marker that says so. The chain is held to 64,000 bytes in all: the global file and the project root's are always loaded, each up to 32,000 bytes, and every other file takes what is left, nearest to the project root first. A file that fits is kept whole, one that does not is cut to what is left, and one that finds nothing left is replaced by a line saying it was not loaded.

A `NANO.md` that is skipped is not replaced by the `CLAUDE.md` beside it: the name that is there decides.

## ncc init

`ncc init` is the first run. It asks which provider (Anthropic, OpenAI, OpenRouter or Ollama), for the key if one is needed and is not already in the environment, and for the model, and then:

1. It writes `~/.nanoclaude/config.toml`, readable by you alone, with every role on the model you chose and a comment on each choice. A `.nanoclaude` directory that it has to create is one only you can enter. The comments in the file say that `plan`, `verify` and `title` are not used yet, and that `bash_timeout_s` and the `Bash` and `Git` entries in its lists are reserved for tools this version does not have. If a configuration is already there it asks first, and the default answer is no.
2. It forgets what `ncc` learned about models, so each is probed again.
3. It checks the key with one small request, sent with the configuration it just wrote. A check that fails is a warning, not an error: the file stays, and your choices are not lost to a mistyped key.

The key is used for that one request and kept nowhere: not in the file, not in the environment of `ncc`, not on the screen. The file names the environment variable and `ncc init` prints the line to add to your shell profile. A key with a space, a line break or a character that is not plain ASCII in it is not sent, and the message says what is wrong and where. It needs a terminal.

| Choice | Adapter | Default model | Key variable |
| --- | --- | --- | --- |
| 1 | `anthropic` | `claude-sonnet-5-5` | `ANTHROPIC_API_KEY` |
| 2 | `openai_compat` (`https://api.openai.com/v1`) | `gpt-5` | `OPENAI_API_KEY` |
| 3 | `openai_compat` (`https://openrouter.ai/api/v1`) | `deepseek/deepseek-v4-pro` | `OPENROUTER_API_KEY` |
| 4 | `ollama` | `qwen3-coder` | none |

It does not write a `NANO.md`.

## Sessions

Every conversation is stored in `~/.nanoclaude/sessions.db`, as it happens. `--continue` and `--resume` load one. Nothing lists them; `sqlite3` does. The tables are `sessions`, `messages` (the conversation the model is shown), `messages_archive` (every message a compaction or `/clear` replaced, with when) and `tool_calls` (the audit record: each call, what was decided and by which rule, and what came of it). A decision is written before the call runs. Arguments are stored with credentials scrubbed. The audit record only grows: a row is never deleted or replaced, and the one update it takes is an outcome, set once on a row that has none, which the database enforces for whoever asks. The outcome is `ok`, `error`, `refused`, `declined` or `cancelled`, the last for a call whose batch was stopped by Ctrl+C, at its confirmation or while a tool ran.

What resuming does not restore is what the conversation had read: the model reads a file again before it edits it.

## Known gaps

- A retry of a provider request is shown as it happens and is not stored, because the audit table is keyed by tool call and has no row for a request.
- The summary that compaction asks for is written by the `compact` role's model from the whole older history, so a small compact model can fail with the history kept intact. The error names the role.
- After Ctrl+C the model is told that calls which had not reported back may or may not have run; the results of calls that had finished are not handed back, and it may repeat them.
- The limits of the defences that keep credentials out, among them what `Glob` lists and a glob rule that is also matched without its leading slash, are in [SECURITY.md](../SECURITY.md).

## Model ids in the examples

Each hosted model id in this document and in the [guide](guide.md) was checked against its provider's live list on the day noted. The Anthropic ids (`claude-sonnet-5-5`, `claude-opus-5-5`, `claude-haiku-5-5`) were checked against Anthropic's models overview on 2026-10-07, the date that the capability table and the price book record. The OpenRouter id (`deepseek/deepseek-v4-pro`) was checked against OpenRouter's public model list on 2026-10-07. The OpenAI id that `ncc init` offers, `gpt-5`, was not: OpenAI's list needs a key to read. Local model names are whatever your server knows them as.
