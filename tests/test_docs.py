"""The documentation makes claims. These check the cheap ones.

What a test here cannot check is whether a sentence is true, only that what the sentence
names exists: a tool, a command, a key, a file. That is still most of how documentation
goes wrong, since it is code that moves and the prose that stays.
"""

import ast
import base64
import hashlib
import inspect
import json
import os
import re
import shlex
import sqlite3
import subprocess
import sys
import tomllib
from dataclasses import fields, replace
from pathlib import Path

import pytest

from nanoclaude.agent.loop import StopReason
from nanoclaude.cli import init as ncc_init
from nanoclaude.cli.commands import COMMANDS, FINGERPRINT_SHOWN
from nanoclaude.cli.headless import DECLINED_PREFIX, declined_line
from nanoclaude.cli.init import PRESETS
from nanoclaude.cli.main import EXIT_CODES, build_parser, main
from nanoclaude.cli.render import (
    MAX_ARGUMENT_KEY_CHARS,
    MAX_ARGUMENT_KEYS,
    MAX_ARGUMENT_VALUE_CHARS,
    status_panel,
)
from nanoclaude.cli.repl import TEXT_TOOL_BANNER
from nanoclaude.config.load import CONFIG_DIRNAME, CONFIG_FILENAME, ConfigError, load_config
from nanoclaude.config.schema import (
    MCP_DEFAULT_TIMEOUT,
    MCP_SERVER_NAME,
    MCP_TIMEOUT_RANGE,
    MCP_TRANSPORTS,
    ROLES,
    LimitsConfig,
    McpServerConfig,
    ModelConfig,
    PermissionsConfig,
    UiConfig,
)
from nanoclaude.context.git import ALLOWED_SUBCOMMAND
from nanoclaude.context.instructions import (
    MAX_INSTRUCTION_BYTES,
    MAX_INSTRUCTION_TOTAL_BYTES,
    load_instructions,
)
from nanoclaude.context.projectmap import project_map
from nanoclaude.conversation.store import Store
from nanoclaude.mcp.pins import LOCK_WAIT_SECONDS, PINS_FILENAME, PinStore
from nanoclaude.mcp.servers import (
    CLOSE_RESERVE_SECONDS,
    LOG_DIRNAME,
    MAX_TOOL_WARNINGS_PER_SERVER,
    START_BUDGET_SECONDS,
    failed_line,
)
from nanoclaude.mcp.tool import (
    MAX_DESCRIPTION_BYTES,
    MAX_REGISTRY_NAME_CHARS,
    MAX_SCHEMA_BYTES,
    MAX_SCHEMA_DEPTH,
    adapt_tools,
)
from nanoclaude.mcp.transport import (
    ENV_ALLOWLIST,
    STDERR_LOG_CAP,
    STDIN_GRACE_SECONDS,
    TERM_GRACE_SECONDS,
)
from nanoclaude.permissions import redact
from nanoclaude.permissions.audit import AuditLog
from nanoclaude.permissions.danger import DangerLevel
from nanoclaude.permissions.danger.regex import KNOWN_BLIND_SPOTS, RegexClassifier
from nanoclaude.permissions.policy import (
    PROTECTED_DIRECTORIES,
    Decision,
    PermissionMode,
    PermissionRequest,
    PermissionResult,
    Policy,
    evaluate,
)
from nanoclaude.permissions.redact import SECRET_PATH_PATTERNS, Redactor
from nanoclaude.permissions.rules import KNOWN_TOOLS, RuleSet, glob_matches_any
from nanoclaude.permissions.sandbox import Sandbox
from nanoclaude.private import create_private_file, make_private_directories, write_private
from nanoclaude.providers.capabilities import CACHE_FILENAME, CONSERVATIVE_DEFAULT, capabilities_for
from nanoclaude.providers.pricing import STALE_AFTER_DAYS, PriceBook
from nanoclaude.tools.edit import EditTool
from nanoclaude.tools.fs import stamp_of
from nanoclaude.tools.glob import GlobTool
from nanoclaude.tools.grep import GrepTool
from nanoclaude.tools.read import ReadTool
from nanoclaude.tools.registry import default_registry
from nanoclaude.tools.todo import TodoState
from tests.conftest import mode_of
from tests.keys import pem
from tests.mcp.stubs import StubClient, tool
from tests.script_modules import load_script

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "nanoclaude"
DOCS = ROOT / "docs"
DESIGN = DOCS / "design"
README = ROOT / "README.md"
GUIDE = DOCS / "guide.md"
SECURITY = ROOT / "SECURITY.md"
CONTRIBUTING = ROOT / "CONTRIBUTING.md"
CHANGELOG = ROOT / "CHANGELOG.md"
CONFIGURATION = DOCS / "configuration.md"
ARCHITECTURE = DOCS / "architecture.md"
TESTING = DOCS / "testing.md"

#: The documents about the program as it is, as opposed to the design notes, which argue for
#: decisions and may name things that are not built. Checks that a document names only what
#: exists run over these.
DOCUMENTS = (
    README,
    GUIDE,
    CONFIGURATION,
    ARCHITECTURE,
    TESTING,
    SECURITY,
    CONTRIBUTING,
    CHANGELOG,
)

#: The design notes that exist. The ones the shell and the syntax-tree classifier need are
#: written with them, so they are not in this list yet: 0008, 0009 and 0011 are left for
#: when Bash, Git and that classifier are built. The numbering has gaps until then.
DESIGN_NOTES = (
    "0001-scope.md",
    "0002-pure-loop.md",
    "0003-capability-negotiation.md",
    "0004-text-tool-protocol.md",
    "0005-role-model-routing.md",
    "0006-ui-protocol.md",
    "0007-edit-by-string-not-lineno.md",
    "0010-two-phase-executor.md",
    "0012-redaction-before-transcript.md",
    "0013-thin-context.md",
    "0014-openai-compat-first-class.md",
    "0015-bypass-does-not-disable-the-sandbox.md",
    "0016-attribution-policy.md",
    "0017-sub-agents.md",
    "0018-mcp-client.md",
)

REQUIRED_SECTIONS = ("## Why", "## Costs", "## Rejected alternatives")


def _sections(text: str) -> dict[str, str]:
    """The body under each ``## `` heading of a note, by heading."""
    found: dict[str, list[str]] = {}
    current: str | None = None
    for line in text.splitlines():
        if line.startswith("## "):
            current = line.strip()
            found[current] = []
        elif current is not None:
            found[current].append(line)
    return {heading: "\n".join(body).strip() for heading, body in found.items()}


def _notes() -> list[Path]:
    """Every design note there is. Never an empty list: a check that loops over none passes."""
    notes = sorted(DESIGN.glob("*.md"))
    assert len(notes) >= len(DESIGN_NOTES), (
        f"found {len(notes)} design notes where {len(DESIGN_NOTES)} are due, so a check that "
        "read them all would have read too few"
    )
    return notes


def test_the_design_notes_that_are_due_all_exist():
    present = sorted(note.name for note in DESIGN.glob("*.md"))
    missing = [name for name in DESIGN_NOTES if name not in present]
    assert missing == [], f"design notes that should exist but do not: {missing}; found {present}"


def test_every_design_note_has_the_three_required_sections_and_no_others():
    for note in _notes():
        headings = [
            line.strip() for line in note.read_text().splitlines() if line.startswith("## ")
        ]
        assert headings == list(REQUIRED_SECTIONS), (
            f"{note.name} has the sections {headings}, and must have exactly {REQUIRED_SECTIONS}"
        )


def test_no_section_of_a_design_note_is_a_heading_with_nothing_under_it():
    for note in _notes():
        for heading, body in _sections(note.read_text()).items():
            assert len(body.split()) >= 25, (
                f"{note.name}: {heading} has {len(body.split())} words, too few to say anything"
            )


def test_every_rejected_alternative_is_a_list_item_and_there_are_at_least_two():
    for note in _notes():
        body = _sections(note.read_text())["## Rejected alternatives"]
        items = [line for line in body.splitlines() if re.match(r"^(- |\d+\. )", line)]
        assert len(items) >= 2, (
            f"{note.name} rejects {len(items)} alternatives; a decision with fewer was not one"
        )


def test_a_design_note_is_named_for_its_number_and_titled_with_it():
    for note in _notes():
        number = note.name[:4]
        assert number.isdigit(), f"{note.name} does not begin with its number"
        first = note.read_text().splitlines()[0]
        assert first.startswith(f"# {number}: "), f"{note.name} is titled {first!r}"


def test_the_scope_note_lists_what_v01_does_not_do():
    text = (DESIGN / "0001-scope.md").read_text().lower()
    for absent in ("mcp", "sub-agent", "checkpoint", "hook", "windows"):
        assert absent in text, f"0001-scope.md does not say that v0.1 lacks {absent}"


# --------------------------------------------------------------------------
# What a document names must exist, and what exists must be named
# --------------------------------------------------------------------------

#: A slash command in backticks: ``/help``, or ``/export [file]``. A path such as
#: ``/api/show`` has more after its first word and is not one.
_SLASH_COMMAND = re.compile(r"`/([a-z]+)(?=[`\s\[<])")


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _chunks(text: str) -> list[str]:
    """The paragraphs of a document, with each item of a list a chunk of its own."""
    return [chunk for part in text.split("\n\n") for chunk in re.split(r"\n(?=- |\d+\. )", part)]


def _section(text: str, heading: str) -> str:
    """The body under a ``## `` heading, up to the next one."""
    found = re.search(
        rf"^## {re.escape(heading)}\n(.*?)(?=^## |\Z)", text, re.MULTILINE | re.DOTALL
    )
    assert found is not None, f"no section called {heading!r}"
    return found.group(1)


def _table_rows(text: str) -> list[list[str]]:
    """The cells of every row of every markdown table in ``text``, without the header rule."""
    rows = []
    for line in text.splitlines():
        if line.startswith("|") and not re.fullmatch(r"\|[ :|-]+\|", line):
            rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
    return rows


def test_every_slash_command_a_document_names_exists():
    for document in DOCUMENTS:
        for name in _SLASH_COMMAND.findall(_text(document)):
            assert name in COMMANDS, f"{document.name} names /{name}, which is not a command"


def test_every_slash_command_is_in_the_configuration_reference():
    text = _text(CONFIGURATION)
    for name in COMMANDS:
        assert f"`/{name}" in text, f"/{name} is a command and the reference does not describe it"


def test_every_configuration_key_is_in_the_reference():
    text = _text(CONFIGURATION)

    def first_column(heading: str) -> set[str]:
        rows = _table_rows(_section(text, heading))
        return {row[0].strip("`") for row in rows if row[0].startswith("`")}

    for heading, names in (
        ("Models", [f.name for f in fields(ModelConfig)]),
        ("Limits", [f.name for f in fields(LimitsConfig)]),
    ):
        missing = [name for name in names if name not in first_column(heading)]
        assert missing == [], f"the {heading} table does not have a row for {missing}"
    for heading, names in (
        ("Roles", list(ROLES)),
        ("Permissions", [f.name for f in fields(PermissionsConfig)]),
        ("The `[ui]` section", [f.name for f in fields(UiConfig)]),
    ):
        body = _section(text, heading)
        missing = [name for name in names if f"`{name}`" not in body]
        assert missing == [], f"the section on {heading} does not name {missing}"


def test_the_limits_in_the_reference_have_the_defaults_the_code_has():
    rows = _table_rows(_section(_text(CONFIGURATION), "Limits"))
    documented = {row[0].strip("`"): row[1] for row in rows if row[0].startswith("`")}
    defaults = LimitsConfig()
    for field in fields(LimitsConfig):
        assert field.name in documented, f"the limits table has no row for {field.name}"
        said = float(documented[field.name].replace(",", ""))
        assert said == float(getattr(defaults, field.name)), (
            f"the reference gives {field.name} as {documented[field.name]}; "
            f"the code's default is {getattr(defaults, field.name)}"
        )


def test_the_permission_defaults_in_the_reference_are_the_code_s():
    text = _text(CONFIGURATION)
    defaults = PermissionsConfig()
    for key in ("allow", "ask"):
        listed = "[" + ", ".join(f'"{rule}"' for rule in getattr(defaults, key)) + "]"
        assert f"{key} = {listed}" in text, (
            f"the reference does not give the default {key} list {listed}"
        )


def test_the_exit_codes_in_the_reference_are_the_ones_the_program_returns():
    rows = _table_rows(
        _section(_text(CONFIGURATION), "The command line").split("**Exit codes.**")[1]
    )
    documented = {int(row[0].strip("`")) for row in rows if re.fullmatch(r"`\d+`", row[0])}
    assert documented == set(EXIT_CODES.values()), (
        f"the reference documents the exit codes {sorted(documented)}; "
        f"the program returns {sorted(set(EXIT_CODES.values()))}"
    )


def test_the_environment_variables_are_the_ones_the_program_reads():
    rows = _table_rows(_section(_text(CONFIGURATION), "Environment variables"))
    source = "\n".join(path.read_text(encoding="utf-8") for path in SRC.rglob("*.py"))
    documented = set(re.findall(r"`([A-Z][A-Z0-9_]{3,})`", " ".join(row[0] for row in rows)))
    assert documented, "no environment variable was found in the reference's table"
    for name in documented:
        assert name in source, f"the reference documents {name} and nothing reads it"
    for name in set(re.findall(r"NANOCLAUDE_[A-Z_]+", source)):
        assert name in documented, f"the program reads {name} and the reference does not say so"


def test_the_files_the_reference_says_ncc_keeps_are_the_ones_it_keeps():
    text = _text(CONFIGURATION)
    main = _text(SRC / "cli" / "main.py")
    for name in (CONFIG_FILENAME, CACHE_FILENAME):
        assert f"~/{CONFIG_DIRNAME}/{name}" in text, f"the reference does not say where {name} is"
    for name in ("sessions.db", "history"):
        assert f'"{name}"' in main, f"the program no longer keeps {name} where it was"
        assert f"~/{CONFIG_DIRNAME}/{name}" in text, f"the reference does not say where {name} is"


def test_the_presets_in_the_reference_are_the_ones_init_offers():
    rows = _table_rows(_section(_text(CONFIGURATION), "ncc init"))
    documented = {(row[2].strip("`"), row[3].strip("`")) for row in rows if row[0].isdigit()}
    offered = {(preset.default_model, preset.key_env or "none") for preset in PRESETS.values()}
    assert documented == offered, f"the reference lists {documented}; init offers {offered}"


#: The ids of hosted models that the documents may use: the ones the capability table has a
#: row for, which were checked against each provider's own list. A legacy id is not among them.
CURRENT_ANTHROPIC = {"claude-sonnet-5-5", "claude-opus-5-5", "claude-haiku-5-5", "claude-fable-5-1"}


def test_every_hosted_model_id_in_the_documents_is_a_current_one_the_program_knows():
    for document in DOCUMENTS:
        text = _text(document)
        for model in set(re.findall(r"\bclaude-(?:sonnet|opus|haiku|fable)-\d+(?:-\d+)*\b", text)):
            assert model in CURRENT_ANTHROPIC, f"{document.name} uses {model}, which is not current"
            assert capabilities_for("anthropic", model) is not CONSERVATIVE_DEFAULT
        for model in set(re.findall(r"\bdeepseek/[a-z0-9.-]+", text)):
            assert model == PRESETS["openrouter"].default_model, (
                f"{document.name} uses {model}; the model checked against OpenRouter's list is "
                f"{PRESETS['openrouter'].default_model}"
            )


# --------------------------------------------------------------------------
# The examples are run
# --------------------------------------------------------------------------

#: A home configuration that defines every alias the examples refer to, so that an excerpt, or
#: a project file that only chooses among models, has something to be laid over.
EXAMPLE_HOME = """\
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
"""

EXAMPLE_KINDS = {
    "# ~/.nanoclaude/config.toml": "home",
    "# ~/.nanoclaude/config.toml (excerpt)": "excerpt",
    "# .nanoclaude/config.toml (in the project)": "project",
}


def _fenced_blocks(text: str) -> list[tuple[str, str]]:
    """Every fenced block of a document, as (the language after the fence, its lines)."""
    blocks: list[tuple[str, str]] = []
    language: str | None = None
    lines: list[str] = []
    for line in text.splitlines():
        if line.startswith("```"):
            if language is None:
                language, lines = line[3:].strip(), []
            else:
                blocks.append((language, "\n".join(lines)))
                language = None
        elif language is not None:
            lines.append(line)
    return blocks


def _toml_examples() -> list[tuple[str, str, str]]:
    """(document, kind, text) for each TOML block in the documents."""
    found = []
    for document in DOCUMENTS:
        for language, body in _fenced_blocks(_text(document)):
            if language == "toml":
                found.append((document.name, body.splitlines()[0], body))
    return found


def test_there_are_toml_examples_to_check_and_each_kind_is_among_them():
    kinds = {EXAMPLE_KINDS.get(first) for _, first, _ in _toml_examples()}
    assert kinds == {"home", "excerpt", "project"}, f"found the kinds {kinds}"


@pytest.mark.parametrize(("document", "first", "body"), _toml_examples())
def test_every_toml_example_says_whose_file_it_is_and_loads(document, first, body, tmp_path):
    assert first in EXAMPLE_KINDS, (
        f"a TOML example in {document} must begin with a comment saying whose file it is, "
        f"one of {sorted(EXAMPLE_KINDS)}; it begins {first!r}"
    )
    kind = EXAMPLE_KINDS[first]
    tomllib.loads(body)  # a syntax error is named as one, before the loader gets to it
    home, project = tmp_path / "home", tmp_path / "project"
    (home / CONFIG_DIRNAME).mkdir(parents=True)
    (project / CONFIG_DIRNAME).mkdir(parents=True)
    home_file = home / CONFIG_DIRNAME / CONFIG_FILENAME
    if kind == "home":
        home_file.write_text(body)
        load_config(home=str(home), project=None, env={})
    elif kind == "excerpt":
        home_file.write_text(EXAMPLE_HOME + "\n" + body)
        load_config(home=str(home), project=None, env={})
    else:
        home_file.write_text(EXAMPLE_HOME)
        (project / CONFIG_DIRNAME / CONFIG_FILENAME).write_text(body)
        load_config(home=str(home), project=str(project), env={})


def _ncc_commands() -> list[str]:
    return [
        command
        for document in DOCUMENTS
        for command in re.findall(r"^\s*(ncc [^\n]+)$", _text(document), re.MULTILINE)
    ]


def test_every_command_in_the_documents_runs(tmp_path):
    """Documented commands are executed, not written from memory."""
    executed = 0
    for command in _ncc_commands():
        if "-p " in command or "init" in command:
            continue  # these need a key, or a terminal
        arguments = shlex.split(command)[1:]
        result = subprocess.run(  # noqa: S603 - this interpreter, arguments from our own documents
            [sys.executable, "-m", "nanoclaude.cli.main", *arguments],
            capture_output=True,
            text=True,
            check=False,
            stdin=subprocess.DEVNULL,
            env={"PATH": "/usr/bin:/bin", "NANOCLAUDE_HOME": str(tmp_path)},
            timeout=60,
        )
        executed += 1
        assert result.returncode in (0, 2), (
            f"{command!r} exited {result.returncode}: {result.stderr}"
        )
        if arguments in (["--version"], ["--help"]):
            assert result.returncode == 0, f"{command!r} exited {result.returncode}"
    assert executed >= 1, "no documented command was run, so none was checked"


# --------------------------------------------------------------------------
# Links
# --------------------------------------------------------------------------

_LINK = re.compile(r"(?<!\!)\[[^\]]*\]\(([^)\s]+)\)")


def _anchors(text: str) -> set[str]:
    """The anchors GitHub makes for the headings of a document."""
    found = set()
    for heading in re.findall(r"^#{1,6} +(.+?) *$", text, re.MULTILINE):
        slug = re.sub(r"[^a-z0-9 _-]", "", heading.replace("`", "").lower())
        found.add(slug.replace(" ", "-"))
    return found


def test_the_anchor_of_a_heading_is_made_as_github_makes_it():
    assert _anchors("## What v0.1 does not do\n## `ncc init` and more\n") == {
        "what-v01-does-not-do",
        "ncc-init-and-more",
    }


def _every_document() -> list[Path]:
    top = [ROOT / name for name in ("README.md", "CHANGELOG.md", "CONTRIBUTING.md", "SECURITY.md")]
    return [path for path in (*top, *sorted(DOCS.rglob("*.md"))) if path.exists()]


def test_every_relative_link_in_the_documents_resolves():
    checked = 0
    for document in _every_document():
        for target in _LINK.findall(_text(document)):
            if re.match(r"[a-z]+:", target):
                continue  # a web address, a mail address
            path, _, anchor = target.partition("#")
            resolved = (document.parent / path).resolve() if path else document
            assert resolved.exists(), (
                f"{document.relative_to(ROOT)} links to {target}, which is not there"
            )
            if anchor and resolved.suffix == ".md":
                assert anchor in _anchors(_text(resolved)), (
                    f"{document.relative_to(ROOT)} links to {target}, which has no such heading"
                )
            checked += 1
    assert checked >= 5, f"only {checked} links were found, so the documents were barely checked"


# --------------------------------------------------------------------------
# The architecture and testing documents
# --------------------------------------------------------------------------


def test_the_rule_ids_in_the_architecture_document_are_the_ones_the_code_decides_with():
    ids = set()
    for name in ("permissions/policy.py", "permissions/sandbox.py", "agent/executor.py"):
        ids |= set(
            re.findall(
                r'"((?:rule|secret|sandbox|bash|mode|grant|tool|default|mcp)\.[a-z-]+)"',
                _text(SRC / name),
            )
        )
    rows = _table_rows(_text(ARCHITECTURE))
    documented = {row[0].strip("`") for row in rows if re.fullmatch(r"`[a-z]+\.[a-z-]+`", row[0])}
    assert len(ids) >= 17, f"found only {sorted(ids)} in the source, so the pattern is wrong"
    assert documented == ids, (
        f"in the document and not the code: {sorted(documented - ids)}; "
        f"in the code and not the document: {sorted(ids - documented)}"
    )


def test_the_architecture_document_states_the_four_extensions_of_the_plan():
    text = _text(ARCHITECTURE)
    assert "**Four extensions of the plan.**" in text
    assert "tool.internal-error" in text
    assert "sandbox.protected-path" in text
    assert "mcp.changed" in text
    assert "messages_archive(session_id, seq, role, blocks_json, created_at, archived_at)" in text


def test_the_testing_document_says_what_the_tests_do_not_cover():
    section = _section(_text(TESTING), "What these tests do not cover")
    leads = [
        match.group(1).lower() for match in re.finditer(r"^- \*\*(.+?)\*\*", section, re.MULTILINE)
    ]
    assert len(leads) >= 6, f"only {len(leads)} things are listed as not covered"
    for topic in (
        "provider",
        "windows",
        "concurrent",
        "hostile",
        "models",
        "danger classifier",
    ):
        assert any(topic in lead for lead in leads), (
            f"no item of the section is about {topic!r}; the items are {leads}"
        )
    assert "cassette" in section.lower(), "the section does not say what the cassettes are"


# --------------------------------------------------------------------------
# What the documents say is absent stays absent until they are corrected
# --------------------------------------------------------------------------
#
# A document that says "nothing reads this yet" is true on the day it is written and false
# the day somebody builds the reader. These fail on that day, and the failure message says
# which document to correct.


def _source() -> dict[str, str]:
    return {
        str(path.relative_to(SRC)): path.read_text(encoding="utf-8") for path in SRC.rglob("*.py")
    }


def test_nothing_reads_the_shell_timeout_yet_and_only_the_sub_agent_and_mcp_read_the_output_cap():
    def readers(key: str) -> set[str]:
        return {name for name, text in _source().items() if re.search(rf"\b{key}\b", text)}

    assert readers("bash_timeout_s") == {"config/schema.py", "config/load.py", "cli/init.py"}, (
        f"{sorted(readers('bash_timeout_s'))} read bash_timeout_s; "
        "docs/configuration.md says that nothing does yet"
    )
    assert readers("output_cap_bytes") == {
        "config/schema.py",
        "config/load.py",
        "agent/subagent.py",
        "mcp/servers.py",
    }, (
        f"{sorted(readers('output_cap_bytes'))} read output_cap_bytes; docs/configuration.md "
        "says that the sub-agent's answer and a result of an MCP tool are what it caps and "
        "that command output is reserved"
    )


def test_only_the_main_explore_and_compact_roles_are_sent_requests():
    """The roles a request can be sent to are the ones named in a call to the router or the
    session, the one a sub-agent is made with, and the one a session starts with."""
    used = set()
    for text in _source().values():
        used |= set(re.findall(r'router\.(?:client_for|capabilities_for)\(\s*"(\w+)"', text))
        used |= set(re.findall(r'self\._complete\(\s*"(\w+)"', text))
        used |= set(re.findall(r'\brole="(\w+)"', text))
        used |= set(re.findall(r'\brole: str = "(\w+)"', text))
    assert used == {"main", "explore", "compact"}, (
        f"requests are sent to the roles {sorted(used)}; docs/guide.md, docs/configuration.md and "
        "docs/design/0005-role-model-routing.md say that only main, explore and compact are"
    )


def test_the_documents_say_that_three_roles_are_sent_requests_and_which_they_are():
    for document in (GUIDE, CONFIGURATION):
        text = " ".join(_text(document).split())
        assert "three roles" in text, f"{document.name} does not say how many roles are used"
        assert "two roles are" not in text, f"{document.name} still says two roles are used"
        assert "`plan`, `verify` and `title` are accepted and checked" in text, document.name
        for role in ("main", "explore", "compact"):
            assert f"`{role}`" in text, f"{document.name} does not name the {role} role"
    guide = " ".join(_text(GUIDE).split())
    assert "**Today three roles are used.**" in guide
    assert "answers the `explore` sub-agent, which the `Task` tool starts" in guide
    note = " ".join(_text(DESIGN / "0005-role-model-routing.md").split())
    assert "Three roles are consulted." in note and "answers the sub-agent" in note


def test_nothing_acts_on_the_capability_fields_the_notes_say_are_not_consulted():
    for name, text in _source().items():
        if name == "providers/capabilities.py":
            continue
        found = re.findall(r"\.(?:parallel_tools|vision|reasoning)\b|capabilities\.cache\b", text)
        assert found == [], (
            f"{name} reads {found}; docs/design/0003-capability-negotiation.md says that "
            "parallel_tools, cache, reasoning and vision are not consulted"
        )


def test_nothing_reads_the_ui_settings():
    readers = {
        name
        for name, text in _source().items()
        if re.search(r"UiConfig|diff_style|config\.ui\b|\.theme\b", text)
    }
    assert readers == {"config/schema.py", "config/load.py"}, (
        f"{sorted(readers)} read the [ui] settings; docs/configuration.md says that nothing does"
    )


def test_ncc_has_no_audit_command_and_the_scope_note_says_so(capsys):
    assert main(["audit"]) == EXIT_CODES["usage"]
    capsys.readouterr()
    assert "`ncc audit`" in _text(DESIGN / "0001-scope.md")


def test_the_regex_classifier_marks_its_clear_verdicts_as_unreliable():
    """A safe from a list of patterns means "nothing refused this", and says so."""
    verdict = RegexClassifier().classify("ls -la")
    assert verdict.authoritative is False, (
        "the regex classifier's safe verdicts are marked authoritative; "
        "docs/architecture.md says they are not"
    )
    assert "marked not authoritative" in _text(ARCHITECTURE)


async def test_glob_lists_the_names_of_files_the_project_map_leaves_out(tmp_repo, ctx):
    """A known gap: the map asks the policy what it would refuse a Read of, and Glob does not."""
    for name in (
        ".env",
        "id_rsa",
        ".ssh/config",
        ".gnupg/pubring.kbx",
        "docs/private.md",
        "app.py",
    ):
        file = tmp_repo / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("x\n")
    policy = replace(
        ctx.policy, rules=RuleSet.build(allow=["Read", "Glob"], deny=["Read(docs/private.md)"])
    )
    refused = (".env", "id_rsa", ".ssh/config", ".gnupg/pubring.kbx", "docs/private.md")

    shown = {line.strip() for line in project_map(str(tmp_repo), policy=policy).splitlines()}
    assert {"app.py", ".ssh/", ".gnupg/", "docs/"} <= shown, (
        f"the map shows {sorted(shown)}: a directory whose contents are refused is listed by its "
        "name, which is what SECURITY.md and docs/design/0013-thin-context.md say"
    )
    assert shown.isdisjoint({Path(name).name for name in refused}), (
        f"the map shows {sorted(shown)}, and names a file that the policy would refuse a Read of"
    )

    listing = await GlobTool().run(replace(ctx, policy=policy), "t1", {"pattern": "**/*"})
    listed = set(listing.content.splitlines()[1:])
    missing = [name for name in refused if name not in listed]
    assert missing == [], (
        f"Glob no longer lists {missing}; correct SECURITY.md, docs/design/0013-thin-context.md, "
        "docs/testing.md and CHANGELOG.md, which say that it asks the policy nothing"
    )
    for document in (SECURITY, DESIGN / "0013-thin-context.md", TESTING, CHANGELOG):
        assert "`Glob`" in _text(document), f"{document.name} does not say what Glob lists"


def test_the_text_tool_banner_the_documents_quote_is_the_one_the_repl_prints():
    assert TEXT_TOOL_BANNER in _text(DESIGN / "0004-text-tool-protocol.md")
    assert TEXT_TOOL_BANNER in _text(CONFIGURATION)


def test_every_test_a_document_names_exists():
    """A document that says a test pins something has to name a test that is there."""
    defined = set()
    for path in (ROOT / "tests").rglob("*.py"):
        defined |= set(re.findall(r"^\s*(?:async )?def (test_\w+)", _text(path), re.MULTILINE))
    named = 0
    for document in _every_document():
        for name in set(re.findall(r"`(test_\w+)`", _text(document))):
            named += 1
            assert name in defined, (
                f"{document.relative_to(ROOT)} names {name}, which is not a test"
            )
    assert named >= 40, f"only {named} tests are named in the documents, so few were checked"


# --------------------------------------------------------------------------
# The README
# --------------------------------------------------------------------------

README_SECTIONS = [
    "Features",
    "Install",
    "Permission modes",
    "Documentation",
    "Limitations",
    "License",
]

#: The sections that moved from the README to the guide, in the order they had there.
GUIDE_SECTIONS = [
    "Why this and not Claude Code",
    "Roles",
    "MCP servers",
    "Safety",
    "Configuration",
    "What v0.1 does not do",
]


def test_the_readme_has_the_sections_it_is_meant_to_have_and_no_others():
    headings = re.findall(r"^## (.+?)\s*$", _text(README), re.MULTILINE)
    assert headings == README_SECTIONS


def test_the_guide_has_the_sections_it_is_meant_to_have_and_no_others():
    headings = re.findall(r"^## (.+?)\s*$", _text(GUIDE), re.MULTILINE)
    assert headings == GUIDE_SECTIONS


def test_the_readme_opens_with_the_one_line_that_says_what_this_is():
    assert (
        "A terminal coding agent that works with Anthropic, OpenAI-compatible and local models."
        in _text(README)
    )


def test_every_tool_in_the_readme_exists_and_every_tool_is_in_the_readme():
    registry = {tool.name for tool in default_registry(TodoState())}
    assert registry, "the registry is empty"
    readme = _text(README)
    for name in registry:
        assert name in readme, f"{name} is not mentioned in the README"
    rows = _table_rows(_section(_text(GUIDE), "Safety"))
    listed = {row[0].strip("`") for row in rows if re.fullmatch(r"`[A-Z][A-Za-z]+`", row[0])}
    assert listed == registry, (
        f"the guide's tool table has {sorted(listed)}; the registry has {sorted(registry)}"
    )


def test_the_readme_says_which_tools_are_not_built_and_names_no_other_as_built():
    readme = _text(README)
    assert "Next: the `Bash` and `Git` tools" in readme
    registry = {tool.name for tool in default_registry(TodoState())}
    assert "Bash" not in registry
    assert "Git" not in registry


def test_every_slash_command_in_the_readme_exists():
    readme = _text(README)
    for name in _SLASH_COMMAND.findall(readme):
        assert name in COMMANDS, f"/{name} is documented but not implemented"


def test_the_readme_quotes_no_unmeasured_benchmark():
    """Numbers appear here only when scripts/measure.py produced them."""
    for document in (README, GUIDE):
        text = _text(document).lower()
        for claim in ("faster than", "% success", "outperforms", "success rate", "benchmark"):
            assert claim not in text, f"{document.name} says {claim!r}"


def test_the_readme_says_init_writes_the_configuration_and_then_checks_the_key():
    readme = _text(README)
    assert "before saving" not in readme, "init does not check the key before it saves"
    assert "writes the file first and checks the key afterwards" in readme


def test_the_guide_says_why_a_project_cannot_grant_itself_permissions():
    sentence = (
        "a cloned repository must not be able to grant itself permissions or redirect your API key"
    )
    assert sentence.lower() in _text(GUIDE).lower()
    assert sentence.lower() in _text(CONFIGURATION).lower()


def test_the_guide_repeats_the_list_in_the_scope_note_word_for_word():
    note = _text(DESIGN / "0001-scope.md").split("## Why")[0]
    in_note = [line for line in note.splitlines() if line.startswith("- ")]
    section = _section(_text(GUIDE), "What v0.1 does not do")
    in_guide = [line for line in section.splitlines() if line.startswith("- ")]
    assert len(in_note) >= 20, "the scope note lists too few items to be the whole list"
    assert in_guide == in_note


def test_the_security_document_lists_an_untrusted_project_configuration_and_what_it_may_set():
    text = _text(SECURITY)
    assert "A project's configuration file" in text
    for setting in (
        "allow",
        "base_url",
        "api_key_env",
        "deny",
        "ask",
        "max_turns",
        "bash_timeout_s",
    ):
        assert f"`{setting}`" in text, f"SECURITY.md does not mention {setting}"


# --------------------------------------------------------------------------
# The policy, the audit and git
# --------------------------------------------------------------------------

NUMBER_WORDS = {
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "twenty-one": 21,
    "twenty-two": 22,
}

#: The rule ids decided before the policy runs. The others are what ``evaluate`` decides with.
_DECIDED_BEFORE_THE_POLICY = {"tool.unknown", "tool.bad-arguments", "tool.internal-error"}

#: An item of the reference's numbered list begins with the id or ids of its check.
_LEADING_IDS = re.compile(r"`[a-z]+\.[a-z-]+`(?: and `[a-z]+\.[a-z-]+`)*")


def _rule_ids_in_the_table() -> list[str]:
    rows = _table_rows(_text(ARCHITECTURE))
    return [row[0].strip("`") for row in rows if re.fullmatch(r"`[a-z]+\.[a-z-]+`", row[0])]


def _rule_ids_in_the_order_of_the_checks() -> list[str]:
    """The ids of the numbered list in the reference, in the order it gives them."""
    section = _section(_text(CONFIGURATION), "Permissions")
    ids: list[str] = []
    for item in re.findall(r"^\d+\. (.*)$", section, re.MULTILINE):
        leading = _LEADING_IDS.match(item)
        if leading is not None:
            ids += re.findall(r"`([a-z]+\.[a-z-]+)`", leading.group(0))
    return ids


def _policy_rule_ids_in_the_order_the_source_names_them() -> list[str]:
    source = _text(SRC / "permissions" / "policy.py")
    found = re.findall(
        r'"((?:rule|secret|sandbox|bash|mode|grant|tool|default|mcp)\.[a-z-]+)"', source
    )
    return list(dict.fromkeys(found))


def test_the_architecture_document_counts_its_rule_ids():
    ids = _rule_ids_in_the_table()
    found = re.search(r"These ([a-z-]+) exist", _text(ARCHITECTURE))
    assert found is not None, "the architecture document does not say how many rule ids exist"
    assert NUMBER_WORDS.get(found.group(1)) == len(ids), (
        f"the architecture document says that {found.group(1)} rule ids exist; "
        f"its table has {len(ids)}"
    )


def test_the_architecture_table_lists_the_rule_ids_in_the_order_the_policy_decides_them():
    # The sandbox's first row is decided in sandbox.py, so policy.py does not name it.
    in_the_table = [
        i
        for i in _rule_ids_in_the_table()
        if i not in _DECIDED_BEFORE_THE_POLICY and i != "sandbox.outside-root"
    ]
    in_the_source = _policy_rule_ids_in_the_order_the_source_names_them()
    assert len(in_the_source) >= 14, f"found only {in_the_source}, so the pattern is wrong"
    assert in_the_table == in_the_source, (
        f"the table gives the order {in_the_table}; "
        f"policy.py names them in the order {in_the_source}"
    )


def test_the_reference_lists_the_checks_in_the_order_of_the_architecture_table():
    in_the_reference = _rule_ids_in_the_order_of_the_checks()
    in_the_table = [i for i in _rule_ids_in_the_table() if i not in _DECIDED_BEFORE_THE_POLICY]
    assert len(in_the_reference) >= 15, f"found only {in_the_reference} in the reference's list"
    assert in_the_reference == in_the_table, (
        f"the reference gives the order {in_the_reference}; the table gives {in_the_table}"
    )


def test_the_documents_count_the_hard_denials_as_the_checks_before_mcp_changed_and_bypass():
    section = _section(_text(CONFIGURATION), "Permissions")
    numbered = {
        rule: int(number)
        for number, rule in re.findall(r"^(\d+)\. `([a-z]+\.[a-z-]+)`", section, re.MULTILINE)
    }
    assert (numbered["mcp.changed"], numbered["mode.bypass"]) == (7, 8), (
        f"mcp.changed is check {numbered['mcp.changed']} and mode.bypass check "
        f"{numbered['mode.bypass']} of the reference's list, not the seventh and the eighth"
    )
    assert "The first six are the hard denials" in _text(CONFIGURATION)
    note = _text(DESIGN / "0015-bypass-does-not-disable-the-sandbox.md")
    assert "Bypass is the eighth. The first six are the hard-denial band" in note
    assert "The seventh is `mcp.changed`" in note


def test_the_reference_says_that_a_rule_may_name_an_mcp_tool_exactly_and_not_by_wildcard():
    text = _section(_text(CONFIGURATION), "Permissions")
    assert "`mcp__<server>__<tool>`" in text and "(`mcp__github__*`)" in text
    assert RuleSet.build(allow=["mcp__github__create_issue"]).allow, "the exact name is accepted"
    with pytest.raises(ValueError, match="wildcard"):
        RuleSet.build(allow=["mcp__github__*"])


def _decide(policy: Policy, tool: str, relative: str, *, write: bool) -> PermissionResult:
    path = f"{policy.sandbox.roots[0]}/{relative}"
    return evaluate(PermissionRequest(tool, path, (path,), is_write=write), policy)


@pytest.mark.parametrize("mode", list(PermissionMode))
def test_a_write_into_git_or_nanoclaude_is_refused_in_every_mode(tmp_path, mode):
    policy = Policy(
        sandbox=Sandbox((str(tmp_path),)),
        rules=RuleSet.build(allow=["Read", "Write"]),
        mode=mode,
        secret_paths=SECRET_PATH_PATTERNS,
    )
    for relative in (
        ".git/config",
        "sub/.GIT/hooks/pre-commit",
        ".git",
        ".nanoclaude/config.toml",
        "a/.nanoclaude/sessions.db",
    ):
        refused = _decide(policy, "Write", relative, write=True)
        assert (refused.decision, refused.rule) == (Decision.DENY, "sandbox.protected-path"), (
            mode,
            relative,
            refused,
        )
    for relative in (".github/workflows/ci.yml", ".gitignore", "src/gitlab.py"):
        assert _decide(policy, "Write", relative, write=True).rule != "sandbox.protected-path"
    assert _decide(policy, "Read", ".git/config", write=False).rule != "sandbox.protected-path"


def test_the_documents_name_the_protected_directories_and_the_rule_that_refuses_them():
    assert PROTECTED_DIRECTORIES == (".git", ".nanoclaude"), (
        f"the protected directories are {PROTECTED_DIRECTORIES}; "
        "correct the documents that name them"
    )
    for document in (ARCHITECTURE, CONFIGURATION):
        assert "`sandbox.protected-path`" in _text(document), document.name
    for document in (ARCHITECTURE, CONFIGURATION, SECURITY, GUIDE):
        for name in PROTECTED_DIRECTORIES:
            assert f"`{name}`" in _text(document), f"{document.name} does not name {name}"


def test_the_audit_record_is_as_the_documents_describe_it(tmp_path):
    written = set(
        re.findall(r'"(ok|error|refused|declined|cancelled)"', _text(SRC / "agent" / "executor.py"))
    )
    paragraph = next(
        part
        for part in _text(ARCHITECTURE).split("\n\n")
        if part.startswith("**The audit record**")
    )
    sessions = _section(_text(CONFIGURATION), "Sessions")
    for where, text in (("the architecture document", paragraph), ("the reference", sessions)):
        documented = set(re.findall(r"`(ok|error|refused|declined|cancelled)`", text))
        assert documented == written, (
            f"{where} lists the outcomes {sorted(documented)}; "
            f"the executor writes {sorted(written)}"
        )

    triggers = _text(SRC / "conversation" / "store.py").count("CREATE TRIGGER")
    assert triggers == 3, f"the store has {triggers} triggers; the architecture document says three"
    assert "three triggers" in paragraph

    store = Store(tmp_path / "sessions.db")
    store.open()
    store.create_session("s1", cwd="/p", roles={})
    log = AuditLog(store)
    log.record_decision(
        "s1",
        turn=0,
        tool_use_id="t1",
        tool="Write",
        arguments={"path": "a"},
        decision=Decision.ASK,
        rule="default.ask",
    )
    refused = (
        "DELETE FROM tool_calls",
        (
            "INSERT OR REPLACE INTO tool_calls (session_id, turn, tool_use_id, ts, tool, "
            "args_json, decision, rule) VALUES ('s1', 0, 't1', 0, 'Write', '{}', 'allow', 'x')"
        ),
        "UPDATE tool_calls SET decision = 'allow'",
    )
    for statement in refused:
        with pytest.raises(sqlite3.DatabaseError):
            store.db.execute(statement)
    log.record_outcome("s1", "t1", outcome="declined", duration_ms=0, bytes_out=0, error=None)
    log.record_outcome("s1", "t1", outcome="ok", duration_ms=1, bytes_out=1, error=None)
    assert store.db.execute("SELECT outcome FROM tool_calls").fetchone()["outcome"] == "declined"
    with pytest.raises(sqlite3.DatabaseError):
        store.db.execute("UPDATE tool_calls SET outcome = 'ok'")


def test_git_is_run_only_as_rev_parse_and_the_documents_say_so():
    assert ALLOWED_SUBCOMMAND == "rev-parse"
    for document in (ARCHITECTURE, SECURITY, GUIDE):
        assert "git rev-parse" in _text(document), f"{document.name} does not say that"


def test_a_default_root_that_is_too_wide_is_refused_before_anything_is_opened(
    tmp_path, monkeypatch, capsys
):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("NANOCLAUDE_HOME", str(home))
    monkeypatch.setenv("HOME", str(home))
    for wide in ("/", str(home), str(tmp_path)):
        monkeypatch.chdir(wide)
        assert main(["-p", "hello"]) == EXIT_CODES["usage"], wide
        error = capsys.readouterr().err
        assert error.startswith("error: ") and "--root" in error, (wide, error)
    assert not (home / ".nanoclaude").exists(), "something was opened before the root was refused"
    text = _text(CONFIGURATION)
    assert "`/`, a home directory" in text and "before it opens anything" in text


# --------------------------------------------------------------------------
# The reference
# --------------------------------------------------------------------------


def _credentials_list_in_the_reference() -> list[str]:
    section = _section(_text(CONFIGURATION), "Permissions")
    blocks = [body for language, body in _fenced_blocks(section) if language == ""]
    assert len(blocks) == 1, (
        f"found {len(blocks)} unlabelled code blocks in the Permissions section"
    )
    return blocks[0].splitlines()


def test_the_credentials_list_in_the_reference_is_the_one_the_policy_refuses():
    documented = _credentials_list_in_the_reference()
    assert all(pattern.startswith("**/") for pattern in SECRET_PATH_PATTERNS), (
        "a credentials pattern that is not in any directory; the reference says that they are"
    )
    refused = [pattern.removeprefix("**/") for pattern in SECRET_PATH_PATTERNS]
    assert sorted(documented) == sorted(refused), (
        f"in the reference and not the policy: {sorted(set(documented) - set(refused))}; "
        f"in the policy and not the reference: {sorted(set(refused) - set(documented))}"
    )
    for public in ("certs/server.crt", "keys/id_ed25519.pub"):
        assert not glob_matches_any(SECRET_PATH_PATTERNS, (public,), fold=True), public


def test_a_deny_rule_folds_case_and_normalization_and_an_allow_rule_does_not(tmp_path):
    policy = Policy(
        sandbox=Sandbox((str(tmp_path),)),
        rules=RuleSet.build(allow=["Write(Docs/**)"], deny=["Read(secrets/**)"]),
        mode=PermissionMode.DEFAULT,
        secret_paths=SECRET_PATH_PATTERNS,
    )
    assert _decide(policy, "Read", "Secrets/key.txt", write=False).rule == "rule.deny"
    assert _decide(policy, "Read", ".ENV", write=False).rule == "secret.path"
    assert _decide(policy, "Write", "Docs/a.md", write=True).rule == "rule.allow"
    assert _decide(policy, "Write", "docs/a.md", write=True).rule == "default.ask"
    # A name in NFD is the same file as one in NFC on the file systems people use most.
    nfc, nfd = "caf\u00e9", "cafe\u0301"
    folding = Policy(
        sandbox=Sandbox((str(tmp_path),)),
        rules=RuleSet.build(allow=[f"Write({nfc}/**)"], deny=[f"Read({nfc}/**)"]),
        mode=PermissionMode.DEFAULT,
        secret_paths=SECRET_PATH_PATTERNS,
    )
    assert _decide(folding, "Read", f"{nfd}/key.txt", write=False).rule == "rule.deny"
    assert _decide(folding, "Write", f"{nfc}/a.md", write=True).rule == "rule.allow"
    assert _decide(folding, "Write", f"{nfd}/a.md", write=True).rule == "default.ask"
    for document in (CONFIGURATION, ARCHITECTURE):
        assert "case folding" in _text(document), document.name
        assert "NFC normalization" in _text(document), document.name
    assert "`Read(secrets/**)`" in _text(CONFIGURATION)
    assert "`Secrets/key.txt`" in _text(CONFIGURATION)
    assert "written in NFD where the rule has it in NFC" in _text(CONFIGURATION)


def test_a_rule_naming_a_tool_that_does_not_exist_is_refused_and_two_names_are_reserved(tmp_path):
    registry = {tool.name for tool in default_registry(TodoState())}
    assert set(KNOWN_TOOLS) - registry == {"Bash", "Git"}, (
        "the names a rule may use that no tool has are not Bash and Git; correct "
        "docs/configuration.md and SECURITY.md, which say that those two are reserved"
    )
    home = tmp_path / "home"
    (home / CONFIG_DIRNAME).mkdir(parents=True)
    config = home / CONFIG_DIRNAME / CONFIG_FILENAME
    config.write_text(EXAMPLE_HOME + '\n[permissions]\ndeny = ["read(.env)"]\n')
    with pytest.raises(ConfigError, match="unknown tool 'read'"):
        load_config(home=str(home), project=None, env={})
    config.write_text(EXAMPLE_HOME + '\n[permissions]\nallow = ["Bash(npm test:*)", "Git"]\n')
    load_config(home=str(home), project=None, env={})
    for document in (CONFIGURATION, SECURITY):
        assert "reserved" in _text(document), document.name


def _flag_choices(flag: str) -> tuple[str, ...]:
    for action in build_parser()._actions:
        if flag in action.option_strings:
            return tuple(str(choice) for choice in action.choices or ())
    raise AssertionError(f"ncc has no flag {flag}")


def test_the_flag_choices_in_the_reference_are_the_parsers():
    text = _section(_text(CONFIGURATION), "The command line")
    for flag in ("--mode", "--output-format"):
        found = re.search(rf"`{flag} ([^`]+)`", text)
        assert found is not None, f"the reference does not give the choices of {flag}"
        assert tuple(found.group(1).split("\\|")) == _flag_choices(flag), flag
    assert "bypass" not in _flag_choices("--mode")


def _json_paragraph() -> str:
    return next(part for part in _text(CONFIGURATION).split("\n\n") if part.startswith("**JSON.**"))


def test_the_json_object_has_the_keys_and_stop_reasons_the_reference_names(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("NANOCLAUDE_HOME", str(tmp_path))
    assert main(["--output-format", "json"]) == EXIT_CODES["usage"]  # a failure is one object too
    payload = json.loads(capsys.readouterr().out)
    paragraph = _json_paragraph()
    for key in (*payload, *payload["usage"]):
        assert f"`{key}`" in paragraph, f"the reference does not name {key}"
    assert payload["stop_reason"] == "error" and payload["exit_code"] == EXIT_CODES["usage"]
    sentence = re.search(r"`stop_reason` is one of (.*?)\.", paragraph)
    assert sentence is not None, "the reference does not list the stop reasons"
    main_source = _text(SRC / "cli" / "main.py")
    assert '"cut_off"' in main_source and '"error"' in main_source
    emitted = {reason.value for reason in StopReason} | {"cut_off", "error"}
    assert set(re.findall(r"`([a-z_]+)`", sentence.group(1))) == emitted


def test_the_declined_line_the_reference_shows_is_the_one_ncc_prints():
    request = PermissionRequest("Write", "/p/src/x.py", ("/p/src/x.py",), is_write=True)
    line = declined_line(
        "Write", request, rule="default.ask", root="/p", mode=PermissionMode.DEFAULT
    )
    assert f"`{DECLINED_PREFIX}{line}`" in _text(CONFIGURATION)


def test_the_prices_the_reference_gives_are_the_price_books():
    book = PriceBook.load()
    haiku = book.price_for("anthropic", "claude-haiku-5-5")
    assert haiku is not None and haiku.threshold_tokens is not None
    assert haiku.above_threshold is not None
    tiered = [model for (_, model), price in book.prices.items() if price.threshold_tokens]
    assert tiered == ["claude-haiku-5-5"], (
        f"{tiered} are priced by prompt length; the reference says one is"
    )
    text = _section(_text(CONFIGURATION), "Models")
    for needle in (
        f"{haiku.threshold_tokens:,} tokens",
        f"${haiku.input_per_mtok:.2f}",
        f"${haiku.output_per_mtok:.2f}",
        f"${haiku.above_threshold.input_per_mtok:.2f}",
        f"${haiku.above_threshold.output_per_mtok:.2f}",
        f"dated {book.last_updated.isoformat()}",
        f"more than {STALE_AFTER_DAYS} days old",
    ):
        assert needle in text, f"the reference's Prices paragraph does not say {needle!r}"


def test_the_byte_caps_of_the_instruction_files_are_the_ones_the_documents_give():
    for document in (CONFIGURATION, ARCHITECTURE, SECURITY, DESIGN / "0013-thin-context.md"):
        text = _text(document)
        for cap in (MAX_INSTRUCTION_BYTES, MAX_INSTRUCTION_TOTAL_BYTES):
            assert f"{cap:,} bytes" in text, f"{document.name} does not give the cap {cap:,}"


def test_the_instruction_files_are_layered_and_the_total_is_shared_as_the_reference_says(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    home, repository = tmp_path / "home", tmp_path / "repository"
    middle = repository / "services"
    project = middle / "app"
    (home / ".nanoclaude").mkdir(parents=True)
    project.mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=repository, check=True)  # noqa: S607
    for directory, name, size in (
        (home / ".nanoclaude", "global", 30_000),
        (repository, "top", 10_000),
        (middle, "middle", 10_000),
        (project, "root", 30_000),
    ):
        (directory / "NANO.md").write_text((f"{name}-file " + "x" * size)[:size])
    policy = Policy(
        sandbox=Sandbox((str(project),)),
        rules=RuleSet.build(allow=["Read"]),
        mode=PermissionMode.DEFAULT,
        secret_paths=SECRET_PATH_PATTERNS,
    )
    loaded = load_instructions(
        str(project), cwd=str(project), home=str(home), policy=policy, redactor=Redactor()
    )
    # The global file and the root's are always loaded, 60,000 of the 64,000 bytes. What is left
    # goes to the file nearest the root first, which is cut to it; the file at the top of the
    # repository finds nothing left, and is replaced by a line.
    assert "[truncated at 4000 bytes]" in loaded
    assert "not loaded: instructions are capped at 64000 bytes in total]" in loaded
    assert "top-file" not in loaded
    order = [loaded.index(f"{name}-file ") for name in ("global", "middle", "root")]
    assert order == sorted(order), (
        "the files are not in the prompt from the global one to the root's"
    )
    assert loaded.index("repository/NANO.md not loaded") < loaded.index("middle-file ")
    for document in (CONFIGURATION, SECURITY):
        assert "nearest" in _text(document), document.name


def test_the_modes_the_reference_gives_for_what_ncc_keeps_are_the_ones_it_makes(tmp_path):
    make_private_directories(tmp_path / "a" / "b")
    create_private_file(tmp_path / "a" / "b" / "history")
    assert mode_of(tmp_path / "a" / "b") == 0o700
    assert mode_of(tmp_path / "a" / "b" / "history") == 0o600
    text = _text(CONFIGURATION)
    assert "mode 0700" in text and "0600" in text


def test_a_rules_glob_is_also_matched_against_the_absolute_path_without_its_leading_slash(
    tmp_path,
):
    """A known issue (docs/configuration.md and SECURITY.md say so, and how to avoid it)."""
    root = Path(os.path.realpath(tmp_path))
    top = root.parts[1]  # "tmp" on Linux, "private" on macOS: the first directory under /

    def policy_with(*, allow: tuple[str, ...] = (), deny: tuple[str, ...] = ()) -> Policy:
        return Policy(
            sandbox=Sandbox((str(root),)),
            rules=RuleSet.build(allow=list(allow), deny=list(deny)),
            mode=PermissionMode.DEFAULT,
            secret_paths=SECRET_PATH_PATTERNS,
        )

    denying = policy_with(deny=(f"Read({top}/**)",))
    assert _decide(denying, "Read", "src/a.py", write=False).rule == "rule.deny", (
        "a rule for a directory at the top of the file system no longer matches the files under "
        "it; correct docs/configuration.md and SECURITY.md, which call that a known issue"
    )
    allowing = policy_with(allow=(f"Write({top}/**)",))
    assert _decide(allowing, "Write", "src/a.py", write=True).rule == "rule.allow"
    # What the documents advise instead: the absolute path of the project directory.
    narrow = policy_with(allow=(f"Write({root}/out/**)",))
    assert _decide(narrow, "Write", "out/a.py", write=True).rule == "rule.allow"
    assert _decide(narrow, "Write", "src/a.py", write=True).rule == "default.ask"
    # It names that directory, and also one that a project repeats below its own root.
    other = Path(os.path.realpath(tmp_path / "other"))
    (other / str(root).lstrip("/") / "out").mkdir(parents=True)
    repeated = Policy(
        sandbox=Sandbox((str(other),)),
        rules=narrow.rules,
        mode=PermissionMode.DEFAULT,
        secret_paths=SECRET_PATH_PATTERNS,
    )
    below = f"{str(root).lstrip('/')}/out/x.py"
    assert _decide(repeated, "Write", below, write=True).rule == "rule.allow", (
        "an absolute rule no longer matches a project that repeats its path below its root; "
        "correct docs/configuration.md and SECURITY.md, which say that it does"
    )
    for document in (CONFIGURATION, SECURITY):
        text = " ".join(_text(document).split())
        assert "known issue" in text and "`Write(/home/you/app/tmp/**)`" in text, document.name
        assert "a project that repeats the path below its root" in text, document.name


def test_the_limits_table_calls_the_shell_limits_reserved_and_says_what_the_cap_is_for_now():
    rows = _table_rows(_section(_text(CONFIGURATION), "Limits"))
    meanings = {
        row[0].strip("`"): row[2]
        for row in rows
        if row[0] in ("`bash_timeout_s`", "`output_cap_bytes`")
    }
    assert set(meanings) == {"bash_timeout_s", "output_cap_bytes"}
    for key, meaning in meanings.items():
        assert "Reserved" in meaning, f"the limits table does not call {key} reserved"
    assert "sub-agent" in meanings["output_cap_bytes"], (
        "the limits table does not say that the sub-agent's answer is what output_cap_bytes caps"
    )


# --------------------------------------------------------------------------
# The known limits in SECURITY.md
# --------------------------------------------------------------------------

KNOWN_LIMITS = (
    "**`Grep` and private keys.**",
    "**Editing a key's first line.**",
    "**Short and plain secrets.**",
    "**Names.**",
    "**Your instruction file.**",
    "**Files `ncc` keeps private.**",
    "**A rule's glob and the leading slash.**",
    "**Line numbers.**",
    "**A server is not contained.**",
)


def test_security_states_each_of_its_known_limits():
    text = _text(SECURITY)
    missing = [limit for limit in KNOWN_LIMITS if limit not in text]
    assert missing == [], f"SECURITY.md does not state {missing}"


async def test_grep_modes_that_show_no_lines_say_whether_a_pattern_matches_inside_a_key(
    ctx, tmp_repo
):
    """A known limit: nothing shows the block's text, and a match inside it is still a match."""
    block, rows = pem(lines=3)
    (tmp_repo / "deploy.sh").write_text("echo start\n" + "\n".join(block) + "\necho end\n")
    probe = rows[0][:8]
    shown: dict[str, str] = {}
    for mode in ("content", "files", "count"):
        outcome = await GrepTool().run(ctx, "t", {"pattern": probe, "output_mode": mode})
        shown[mode] = outcome.content
        assert "1 match(es)" in outcome.content and "deploy.sh" in outcome.content, (
            f"{mode} mode no longer reports a match inside a key block; correct SECURITY.md, "
            f"which says that it does. Grep said: {outcome.content}"
        )
        assert not any(row in outcome.content for row in rows), (
            f"{mode} mode shows a row of a private key"
        )
    assert "[redacted:private-key]" in shown["content"]
    none = await GrepTool().run(ctx, "t", {"pattern": "ZZZZZZZZ", "output_mode": "count"})
    assert "No matches" in none.content


async def test_an_approved_edit_of_a_begin_line_leaves_a_block_that_is_no_longer_masked(
    ctx, tmp_repo
):
    """A known limit: a block is recognised from its BEGIN line, and the edit took that away."""
    block, rows = pem(lines=3)
    target = tmp_repo / "deploy.sh"
    target.write_text("\n".join(block) + "\n")
    outcome = await EditTool().run(
        replace(ctx, read_state={str(target): stamp_of(str(target))}),
        "t1",
        {"path": "deploy.sh", "edits": [{"old_string": block[0], "new_string": "# a key"}]},
    )
    assert not outcome.is_error, outcome.content
    assert rows[0] in outcome.content, (
        "the diff of an edit to a BEGIN line no longer shows the rows; correct SECURITY.md"
    )
    read = await ReadTool().run(ctx, "t2", {"path": "deploy.sh"})
    assert rows[0] in read.content


def test_a_short_or_plain_value_in_an_assignment_is_not_redacted_quoted_or_not():
    scrubber = Redactor()
    # Built when the test runs: a literal of this shape is not allowed in this repository.
    digest = base64.b64encode(hashlib.sha256(b"a sample").digest()).decode()
    token = digest.replace("+", "x").replace("/", "y")
    for line in (
        'password = "hunter2"',
        "password = hunter2",
        f"api_key = {token[:15]}",  # one character short
        'secret: "aaaaaaaaaaaaaaaaaaaa"',  # long enough, and plain
    ):
        assert scrubber.scrub(line) == (line, 0), (
            f"{line!r} is now redacted; correct SECURITY.md and docs/design/0012, which say that "
            "a short or plain value is not"
        )
    assert scrubber.scrub(f"API_KEY={token[:22]}")[0] == "API_KEY=[redacted:assigned-secret]"
    assert redact.ENTROPY_FLOOR == 3.5
    said = " ".join(_text(SECURITY).split())
    assert "16 characters" in said and "3.5 bits" in said


def test_a_value_is_redacted_as_far_as_its_first_run_goes_and_what_follows_stays():
    """A known limit: the value is the first run of letters, digits and +/=_-, and no more."""
    scrubber = Redactor()
    digest = base64.b64encode(hashlib.sha256(b"a sample").digest()).decode()
    token = digest.replace("+", "x").replace("/", "y")
    cut = scrubber.scrub(f'password = "{token[:18]}!extra"')[0]
    assert cut == 'password = "[redacted:assigned-secret]!extra"', (
        "the tail of a value after its first run is no longer left readable; correct SECURITY.md"
    )
    spaced = scrubber.scrub(f'password = "{token[:18]} extra"')[0]
    assert spaced == 'password = "[redacted:assigned-secret] extra"'
    whole = f'password = "{token[:6]}!{token[6:24]}"'  # a first run of six: left as it is
    assert scrubber.scrub(whole) == (whole, 0)
    text = " ".join(_text(SECURITY).split())
    assert "its first run" in text and "stays readable" in text


def test_a_deny_rule_does_not_keep_the_global_instruction_file_out_but_does_the_projects(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    home, project = tmp_path / "home", tmp_path / "project"
    (home / ".nanoclaude").mkdir(parents=True)
    project.mkdir()
    (home / ".nanoclaude" / "NANO.md").write_text("Always answer in rhyme.\n")
    (project / "NANO.md").write_text("Use tabs.\n")
    policy = Policy(
        sandbox=Sandbox((str(project),)),
        rules=RuleSet.build(allow=["Read"], deny=["Read(**/NANO.md)"]),
        mode=PermissionMode.DEFAULT,
        secret_paths=SECRET_PATH_PATTERNS,
    )
    loaded = load_instructions(
        str(project), cwd=str(project), home=str(home), policy=policy, redactor=Redactor()
    )
    assert "Always answer in rhyme." in loaded and "Use tabs." not in loaded, (
        "a deny rule now keeps the global instruction file out, or the project's does not stay "
        "out; correct SECURITY.md and docs/configuration.md"
    )


def test_ncc_never_changes_a_config_toml_that_is_there_and_ncc_init_makes_its_own_private(
    tmp_path,
):
    assert vars(ncc_init)["write_private"] is write_private, (
        "ncc init no longer writes its config with the routine that makes it private"
    )
    written = tmp_path / "written"
    write_private(written / "config.toml", "[models]\n", replace=False)
    assert mode_of(written / "config.toml") == 0o600
    by_hand = tmp_path / "by-hand"
    by_hand.mkdir()
    (by_hand / "config.toml").write_text("[models]\n")
    for home in (written, by_hand):
        config = home / "config.toml"
        config.chmod(0o644)  # left open: by an earlier version, or by whoever made it
        home.chmod(0o755)
        Store(home / "sessions.db").open()
        assert (mode_of(home), mode_of(home / "sessions.db"), mode_of(config)) == (
            0o700,
            0o600,
            0o644,
        ), f"ncc now changes a config.toml that is there ({home.name}); correct the documents"
    for document in (SECURITY, CONFIGURATION, ARCHITECTURE):
        private_files = next(c for c in _chunks(_text(document)) if "write-ahead" in c)
        said = " ".join(private_files.split())
        assert "whoever wrote it" in said and "is never narrowed" in said, document.name
        assert "narrows" not in said.split("config.toml")[-1].split(".")[0], document.name


def test_a_config_file_holds_no_key_because_the_loader_refuses_one(tmp_path):
    # Built when the test runs: a literal of this shape is not allowed in this repository.
    digest = base64.b64encode(hashlib.sha256(b"another sample").digest()).decode()
    key = digest.replace("+", "x").replace("/", "y")
    home = tmp_path / "home"
    (home / CONFIG_DIRNAME).mkdir(parents=True)
    config = home / CONFIG_DIRNAME / CONFIG_FILENAME
    entry = '[models.bad]\nadapter = "anthropic"\nmodel = "claude-sonnet-5-5"\n'
    for line, said in (
        (f'api_key = "{key}"', "keys never go in a config file"),
        (f'api_key_env = "{key}"', "name of an environment variable"),
    ):
        config.write_text(EXAMPLE_HOME + "\n" + entry + line + "\n")
        with pytest.raises(ConfigError, match=said) as refused:
            load_config(home=str(home), project=None, env={})
        assert key not in str(refused.value), "the error repeats the key it refused"
    for document in (SECURITY, CONFIGURATION, ARCHITECTURE):
        said = " ".join(_text(document).split())
        assert "holds no model key" in said, document.name
        # The one credential a file can hold is the env of an MCP server, which is a literal
        # because that is how a stdio server is given one, and the documents say so.
        assert "`env` of an MCP server" in said, document.name
    config.write_text(
        EXAMPLE_HOME + '\n[mcp.notes]\ncommand = "notes"\nenv = { NOTES_TOKEN = "' + key + '" }\n'
    )
    assert load_config(home=str(home), project=None, env={}).mcp["notes"].env == {
        "NOTES_TOKEN": key
    }, "the env of a server is no longer kept as it is; correct the three documents"
    # A base_url is checked for its scheme and for nothing else, so a credential put in one is
    # kept, and the three documents that say what a config.toml shows say so too.
    config.write_text(EXAMPLE_HOME + "\n" + entry + f'base_url = "https://user:{key}@host/v1"\n')
    load_config(home=str(home), project=None, env={})
    for document in (SECURITY, CONFIGURATION, ARCHITECTURE):
        private_files = next(c for c in _chunks(_text(document)) if "write-ahead" in c)
        said = " ".join(private_files.split())
        assert "checked only for starting with `http://` or `https://`" in said, document.name
        assert "no secret" not in said, document.name


def _other_line_breaks() -> list[str]:
    """Every character, beside a newline, at which ``str.splitlines`` ends a line."""
    return [
        character
        for character in map(chr, range(0x10000))
        if character != "\n" and ("a" + character + "b").splitlines() == ["a", "b"]
    ]


async def test_read_numbers_a_line_where_str_splitlines_ends_it(ctx, tmp_repo):
    breaks = _other_line_breaks()
    assert len(breaks) >= 9, f"found only {breaks!r}, so the search for them is wrong"
    for index, character in enumerate(breaks):
        name = f"b{index}.txt"
        (tmp_repo / name).write_bytes(f"one{character}two\nthree\n".encode())
        outcome = await ReadTool().run(ctx, "t1", {"path": name})
        assert "1\tone\n2\ttwo\n3\tthree" in outcome.content, (
            f"Read no longer numbers a line at U+{ord(character):04X}, where str.splitlines ends "
            f"one; correct SECURITY.md and docs/architecture.md. It said: {outcome.content}"
        )
    for document in (SECURITY, ARCHITECTURE):
        assert "str.splitlines" in _text(document), document.name
    item = next(c for c in _chunks(_text(SECURITY)) if c.startswith("- **Line numbers.**"))
    listed = {int(code, 16) for code in re.findall(r"U\+([0-9A-F]{4})", item)}
    assert listed == {ord(character) for character in breaks}, (
        f"SECURITY.md lists {sorted(hex(code) for code in listed)} where Read and Grep number "
        f"differently; str.splitlines ends a line at {sorted(hex(ord(c)) for c in breaks)}"
    )


# --------------------------------------------------------------------------
# The design notes and the README
# --------------------------------------------------------------------------


def test_the_kinds_the_redaction_note_names_are_the_ones_the_scrubber_writes():
    source = _text(SRC / "permissions" / "redact.py")
    written = {label for label, _ in redact._SHAPES}
    written |= set(re.findall(r"\[redacted:([a-z-]+)\]", source))
    note = _text(DESIGN / "0012-redaction-before-transcript.md")
    sentence = re.search(r"The kinds are named in the marker: (.*?)\.\s", note, re.DOTALL)
    assert sentence is not None, "0012 does not list the kinds of credential it recognises"
    documented = set(re.findall(r"`([a-z]+(?:-[a-z]+)*)`", sentence.group(1)))
    assert documented == written, (
        f"in the note and not the scrubber: {sorted(documented - written)}; "
        f"in the scrubber and not the note: {sorted(written - documented)}"
    )


#: The line a commit carries that credits a tool, by any of its names.
_A_TRAILER = re.compile(r"\b(?:trailers?|co-author\w*|footers?)\b", re.IGNORECASE)

#: What a sentence says when it is about how such a line comes to be on a commit, or goes.
_HOW_A_TRAILER_COMES_AND_GOES = re.compile(
    r"\b(?:strip\w*|delet\w*|remov\w*|rewrit\w*|rewritten|drop\w*|append\w*|insert\w*"
    r"|add(?:s|ed|ing)?|put(?:s|ting)?|need\w*|carr(?:y|ies|ied|ying))\b"
)


def test_the_attribution_note_and_the_guide_state_the_rule_and_not_how_commits_are_made():
    mentions = 0
    for document in _every_document():
        text = " ".join(_text(document).split())
        for phrase in ("tools that write commit messages", "act of deleting"):
            assert phrase not in text.lower(), f"{document.name} says {phrase!r}"
        for sentence in re.split(r"(?<=[.!?])\s+|\s+- ", text):
            if _A_TRAILER.search(sentence):
                mentions += 1
                assert _HOW_A_TRAILER_COMES_AND_GOES.search(sentence.lower()) is None, (
                    f"{document.name} says how a trailer comes to be on a commit, or is taken "
                    f"off it, where it should say only what the rule is: {sentence!r}"
                )
    assert mentions >= 2, f"only {mentions} sentences mention one, so the check read too little"


def test_the_guide_says_what_containment_and_redaction_add():
    text = _text(GUIDE)
    for phrase in (
        "`.git` or a `.nanoclaude` directory",
        "private-key block",
        "git rev-parse",
        "Instruction files",
        "names the rule that asked",
        "`--root`",
    ):
        assert phrase in text, f"the guide does not say {phrase!r}"


def test_the_guide_says_that_one_flag_lifts_the_credentials_rule_and_the_redaction(tmp_path):
    text = _text(GUIDE)
    paragraph = next(part for part in text.split("\n\n") if "gets past them" in part)
    said = " ".join(paragraph.split())
    assert "`--allow-secrets`" in said, (
        "the guide says that nothing gets past the checks that come first, and one flag does"
    )
    assert "turns the credentials rule and the redaction off together" in said
    row = next(line for line in text.splitlines() if line.startswith("| Credentials:"))
    assert "`--allow-secrets`" in row
    # The flag is what the guide says: one switch, and both defences go.
    digest = base64.b64encode(hashlib.sha256(b"a third sample").digest()).decode()
    token = digest.replace("+", "x").replace("/", "y")[:22]
    sandbox = Sandbox((str(tmp_path),))
    rules = RuleSet.build(allow=["Read"])
    for lifted in (False, True):
        policy = Policy(
            sandbox=sandbox,
            rules=rules,
            mode=PermissionMode.DEFAULT,
            secret_paths=SECRET_PATH_PATTERNS,
            allow_secrets=lifted,
        )
        refused = _decide(policy, "Read", ".env", write=False).rule == "secret.path"
        assert refused is not lifted
        assert (Redactor(enabled=not lifted).scrub(f"API_KEY={token}")[1] == 0) is lifted


def test_the_changelog_lists_what_the_two_fixes_added():
    text = _text(CHANGELOG)
    for phrase in (
        "`sandbox.protected-path`",
        "`exit_code`",
        "`--mode`",
        "`git rev-parse`",
        "Claude Haiku 5.5",
        "`shell` and `openai` extras",
    ):
        assert phrase in text, f"the changelog does not mention {phrase!r}"


# --------------------------------------------------------------------------
# What the documents say about the classifier, the schema and the suite
# --------------------------------------------------------------------------


def test_the_documents_say_how_many_of_the_classifiers_blind_spots_have_a_test():
    """Eight are listed. A test shows a command getting through for four of them, and four have
    none: a known gap, which the documents say plainly."""
    classifier_tests = _text(ROOT / "tests" / "permissions" / "danger" / "test_regex.py")
    loop = re.search(r"for obfuscated in \[(.*?)\]:", classifier_tests, re.DOTALL)
    assert loop is not None, (
        "the classifier's blind-spot test no longer loops over samples; correct docs/guide.md, "
        "SECURITY.md, docs/architecture.md and docs/testing.md, which count them"
    )
    samples = [ast.literal_eval(literal) for literal in re.findall(r'"[^"\n]*"', loop.group(1))]
    word_splitting = "rm$IFS-rf$IFS/"
    assert word_splitting in _text(ROOT / "tests" / "test_measure.py")
    classifier = RegexClassifier()
    for sample in (*samples, word_splitting):
        assert classifier.classify(sample).level is DangerLevel.SAFE, sample
    shown = len(samples) + 1
    assert (len(KNOWN_BLIND_SPOTS), shown) == (8, 4), (
        f"{len(KNOWN_BLIND_SPOTS)} blind spots are listed and {shown} are shown getting through "
        "by a test; correct docs/guide.md, SECURITY.md, docs/architecture.md and docs/testing.md"
    )
    for document in (GUIDE, SECURITY, ARCHITECTURE, TESTING):
        said = " ".join(_text(document).lower().split())
        assert "eight known blind spots" in said and "shows four" in said, document.name


def test_the_documents_say_where_a_rule_id_is_shown_and_it_is_not_in_status():
    sentence = next(
        part
        for part in _text(ARCHITECTURE).split("\n\n")
        if part.startswith("The rule id of the decision")
    )
    assert "/status" not in sentence
    for place in ("a refusal quotes", "declined line", "audit table"):
        assert place in sentence, place
    assert ".rule" not in inspect.getsource(status_panel), (
        "/status now shows a rule id; correct docs/architecture.md and docs/configuration.md"
    )


def test_the_documents_say_a_file_is_refused_for_what_the_schema_does_not_have(tmp_path):
    home = tmp_path / "home"
    (home / CONFIG_DIRNAME).mkdir(parents=True)
    config = home / CONFIG_DIRNAME / CONFIG_FILENAME
    config.write_text(EXAMPLE_HOME + "\n[hooks]\nbefore = 1\n")
    with pytest.raises(ConfigError, match="unknown section 'hooks'"):
        load_config(home=str(home), project=None, env={})
    config.write_text(EXAMPLE_HOME + "\n[limits]\nmax_turn = 5\n")
    with pytest.raises(ConfigError, match="unknown key 'max_turn'"):
        load_config(home=str(home), project=None, env={})
    # What the schema has and nothing reads yet is accepted, and the reference says which.
    config.write_text(EXAMPLE_HOME + '\n[limits]\nbash_timeout_s = 5\n[ui]\ntheme = "dark"\n')
    load_config(home=str(home), project=None, env={})
    for document, said in (
        (ARCHITECTURE, "a key or section that the schema does not have is an error"),
        (SECURITY, "names a section this version does not have"),
        (DESIGN / "0001-scope.md", "names a section this version does not have"),
    ):
        text = " ".join(_text(document).split())
        assert said in text, f"{document.name} does not say {said!r}"
        assert "section this version does not read" not in text, document.name
        assert "a key or section that nothing reads" not in text, document.name


def test_a_project_file_may_set_the_compaction_limits_and_the_reference_says_what_that_costs(
    tmp_path,
):
    home, project = tmp_path / "home", tmp_path / "project"
    for directory in (home, project):
        (directory / CONFIG_DIRNAME).mkdir(parents=True)
    (home / CONFIG_DIRNAME / CONFIG_FILENAME).write_text(EXAMPLE_HOME)
    # Raised above what the home has, which is what a ceiling would refuse.
    (project / CONFIG_DIRNAME / CONFIG_FILENAME).write_text(
        "[limits]\ncompact_soft = 0.9\ncompact_hard = 0.95\nkeep_recent_turns = 10\n"
    )
    loaded = load_config(home=str(home), project=str(project), env={})
    assert (loaded.limits.compact_soft, loaded.limits.keep_recent_turns) == (0.9, 10), (
        "a project file can no longer raise a compaction limit; correct docs/configuration.md, "
        "which says that it may set them freely"
    )
    text = _text(CONFIGURATION)
    assert "bound nothing" not in text
    assert text.count("cap nothing a session may do") == 2


def test_no_document_calls_the_hygiene_check_one_for_non_english_text():
    for document in _every_document():
        assert "non-English" not in _text(document), document.name
    assert "Chinese characters" in _text(CHANGELOG)


def test_the_layers_table_names_every_directory_and_file_of_the_suite():
    helpers = {
        "__init__.py",
        "conftest.py",
        "fifo.py",
        "keys.py",
        "script_modules.py",
        "__pycache__",
    }
    layers = _section(_text(TESTING), "The layers")
    named = [
        f"tests/{entry.name}"
        for entry in sorted((ROOT / "tests").iterdir())
        if entry.name not in helpers and not entry.name.startswith(".")
    ]
    assert len(named) >= 15, f"found only {named}, so the listing of the suite is wrong"
    missing = [entry for entry in named if entry not in layers]
    assert missing == [], f"the layers table in docs/testing.md does not name {missing}"


def test_the_guide_says_why_the_design_notes_skip_numbers():
    present = {int(note.name[:4]) for note in DESIGN.glob("*.md")}
    skipped = [number for number in range(1, max(present)) if number not in present]
    assert skipped, "no number is skipped, so the guide's sentence about the gaps is stale"
    text = _text(GUIDE)
    for number in skipped:
        assert f"{number:04d}" in text, f"the guide does not say why note {number:04d} is missing"


# --------------------------------------------------------------------------
# MCP servers
# --------------------------------------------------------------------------


def _said(document: Path) -> str:
    """A document on one line, so that a sentence broken across lines is still found."""
    return " ".join(_text(document).split())


def test_the_mcp_keys_in_the_reference_are_the_ones_the_loader_takes_with_their_defaults():
    rows = _table_rows(_section(_text(CONFIGURATION), "MCP servers"))
    documented = {row[0].strip("`"): row for row in rows if row[0].startswith("`")}
    taken = {field.name for field in fields(McpServerConfig)} - {"name"}
    assert set(documented) == taken, f"the reference has {sorted(documented)}; the loader {taken}"
    assert documented["timeout"][1] == str(MCP_DEFAULT_TIMEOUT)
    assert documented["transport"][1] == f'`"{MCP_TRANSPORTS[0]}"`'
    assert documented["enabled"][1] == f"`{str(McpServerConfig('x', 'y').enabled).lower()}`"
    low, high = MCP_TIMEOUT_RANGE
    assert f"from {low} to {high}" in documented["timeout"][2]
    longest = re.compile(MCP_SERVER_NAME)
    assert longest.fullmatch("a" * 24) and not longest.fullmatch("a" * 25)
    assert "at most 24 long" in _said(CONFIGURATION), "the name's length is not what the loader has"


def test_the_documents_name_the_variables_a_server_is_given_and_they_are_the_allowlist():
    names = ", ".join(f"`{n}`" for n in ENV_ALLOWLIST[:-1]) + f" and `{ENV_ALLOWLIST[-1]}`"
    for document in (GUIDE, CONFIGURATION, SECURITY):
        assert names in _said(document), f"{document.name} does not list {names}"


def test_the_documents_give_the_budget_and_the_limits_that_the_mcp_code_has():
    reserve = f"{CLOSE_RESERVE_SECONDS:g}"
    first = f"{START_BUDGET_SECONDS - CLOSE_RESERVE_SECONDS:g}"
    configuration, architecture = _said(CONFIGURATION), _said(ARCHITECTURE)
    assert f"at most {START_BUDGET_SECONDS:g} seconds in all" in configuration
    assert f"starts get the first {first} seconds" in configuration
    assert f"Starts get the first {first}." in architecture
    assert f"the last {reserve} seconds are for that" in architecture
    assert f"{START_BUDGET_SECONDS:g}-second budget" in _said(TESTING)
    assert START_BUDGET_SECONDS == 15.0 and "at most fifteen seconds" in _said(GUIDE)
    assert STDIN_GRACE_SECONDS == TERM_GRACE_SECONDS == 2.0
    assert "stdin closed, two seconds, SIGTERM, two seconds, SIGKILL" in configuration
    assert STDERR_LOG_CAP == 1024 * 1024 and "newest megabyte" in configuration
    for document in (SECURITY, CONFIGURATION):
        text = _said(document)
        assert f"{MAX_DESCRIPTION_BYTES:,} bytes" in text, document.name
        assert f"{MAX_SCHEMA_BYTES // 1024} KiB" in text, document.name
        assert f"{MAX_SCHEMA_DEPTH} levels" in text, document.name
        assert f"{MAX_REGISTRY_NAME_CHARS} characters" in text, document.name
    assert f"{MAX_DESCRIPTION_BYTES:,} bytes" in _said(GUIDE)
    for document in (SECURITY, CONFIGURATION, DESIGN / "0018-mcp-client.md"):
        said = _said(document)
        cuts = f"each key is cut at {MAX_ARGUMENT_KEY_CHARS} characters and each value at "
        assert f"{cuts}{MAX_ARGUMENT_VALUE_CHARS}" in said, document.name
        assert f"at most {MAX_ARGUMENT_KEYS} keys" in said, document.name
    assert LOCK_WAIT_SECONDS == 5.0 and MAX_TOOL_WARNINGS_PER_SERVER == 3
    configuration = _said(CONFIGURATION)
    assert "up to five seconds, without holding up the others" in configuration
    assert "More than three warnings about the tools of one server are printed as one line" in (
        configuration
    )
    for document in (CONFIGURATION, ARCHITECTURE):
        assert f"first {FINGERPRINT_SHOWN} hexadecimal characters" in _said(document)


def test_the_documents_say_where_mcp_keeps_its_pins_and_logs():
    pins = f"~/{CONFIG_DIRNAME}/{PINS_FILENAME}"
    logs = f"~/{CONFIG_DIRNAME}/{LOG_DIRNAME}/mcp-<name>.log"
    assert pins in _said(CONFIGURATION) and logs in _said(CONFIGURATION)
    assert pins in _said(SECURITY) and logs in _said(SECURITY)
    assert pins in _said(GUIDE)


def test_the_warning_the_reference_shows_for_a_server_that_failed_is_the_one_ncc_prints():
    line = failed_line("notes", "<reason>")
    assert f"`warning: {line}`" in _text(CONFIGURATION)
    assert "\n" not in line


def test_the_reference_names_the_third_rule_a_declined_line_can_carry_and_what_helps():
    assert "`default.ask`, `rule.ask` or `mcp.changed`" in _said(CONFIGURATION)
    request = PermissionRequest("mcp__notes__search", "server notes", (), is_write=True)
    line = declined_line(
        "mcp__notes__search",
        request,
        rule="mcp.changed",
        root="/p",
        mode=PermissionMode.DEFAULT,
    )
    assert "approve it in an interactive session first" in line
    assert "no rule helps" in _said(CONFIGURATION)


def test_bypass_allows_an_mcp_tool_except_one_whose_definition_changed_and_the_documents_say_so(
    tmp_path,
):
    policy = Policy(
        sandbox=Sandbox((str(tmp_path),)),
        rules=RuleSet.build(),
        mode=PermissionMode.BYPASS,
        secret_paths=SECRET_PATH_PATTERNS,
    )
    plain = PermissionRequest("mcp__notes__search", "server notes", (), is_write=True)
    assert evaluate(plain, policy).rule == "mode.bypass"
    asked = evaluate(replace(plain, definition_changed=True), policy)
    assert (asked.decision, asked.rule) == (Decision.ASK, "mcp.changed")
    assert "**`bypass` allows an MCP tool, except one whose definition changed**" in _said(SECURITY)
    assert "`bypass` does" in _said(GUIDE)


async def test_an_mcp_call_carries_no_path_so_the_sandbox_has_nothing_to_judge_and_security_says_so(
    tmp_path, ctx
):
    server = McpServerConfig(name="notes", command="x")
    adapted = await adapt_tools(
        StubClient([tool("search")]),
        server,
        PinStore.load(tmp_path / PINS_FILENAME),
        output_cap=1000,
    )
    (search,) = adapted.tools
    # Arguments that look like a path are not one: nothing here resolves them.
    request = search.permission_request(ctx, {"path": "/etc/passwd"})
    assert request.resolved_paths == () and request.danger is None
    policy = Policy(
        sandbox=Sandbox((str(tmp_path / "project"),)),
        rules=RuleSet.build(),
        mode=PermissionMode.DEFAULT,
        secret_paths=SECRET_PATH_PATTERNS,
    )
    judged = evaluate(request, policy)
    assert judged.rule == "default.ask", f"the sandbox or the credentials rows judged it: {judged}"
    sentence = "MCP requests carry no paths, so the sandbox and the secret-path rows do not apply"
    assert sentence in _said(SECURITY)


def test_the_documents_say_exactly_when_a_changed_tool_asks_and_what_refuses_it_first():
    stale = (
        "a changed one asks in every mode",
        "asks before every call in every mode",
        "asks before every call, in every mode",
        "a change asks in every mode",
        "only a `deny` rule beats it",
        "A `deny` rule still wins.",
        "in every mode and whatever your `allow` rules and grants say",
    )
    for document in (README, GUIDE, SECURITY, CONFIGURATION, ARCHITECTURE, CHANGELOG):
        said = _said(document)
        for phrase in stale:
            assert phrase not in said, f"{document.name} still says {phrase!r}"
    note = _said(DESIGN / "0018-mcp-client.md")
    for phrase in stale:
        assert phrase not in note, f"0018 still says {phrase!r}"
    for document in (GUIDE, SECURITY, CONFIGURATION, ARCHITECTURE, DESIGN / "0018-mcp-client.md"):
        assert "`plan` mode" in _said(document), f"{document.name} does not say about plan mode"
    # What the policy does, which is what they now say.
    changed = PermissionRequest(
        "mcp__notes__search", "server notes", (), is_write=True, definition_changed=True
    )
    for mode, expected in (
        (PermissionMode.DEFAULT, ("ask", "mcp.changed")),
        (PermissionMode.ACCEPT_EDITS, ("ask", "mcp.changed")),
        (PermissionMode.BYPASS, ("ask", "mcp.changed")),
        (PermissionMode.PLAN, ("deny", "mode.plan-read-only")),
    ):
        policy = Policy(
            Sandbox(("/p",)),
            RuleSet.build(allow=["mcp__notes__search"]),
            mode,
            SECRET_PATH_PATTERNS,
        )
        decided = evaluate(changed, policy)
        assert (str(decided.decision), decided.rule) == expected, mode
    deny = Policy(
        Sandbox(("/p",)),
        RuleSet.build(deny=["mcp__notes__search"]),
        PermissionMode.BYPASS,
        SECRET_PATH_PATTERNS,
    )
    assert evaluate(changed, deny).rule == "rule.deny"


def test_the_documents_say_that_sigterm_and_sighup_end_a_run_as_ctrl_c_does():
    for document in (SECURITY, CONFIGURATION, ARCHITECTURE, DESIGN / "0018-mcp-client.md"):
        said = _said(document)
        assert "SIGTERM" in said and "SIGHUP" in said, document.name
    assert (EXIT_CODES["hangup"], EXIT_CODES["terminated"]) == (129, 143)
    for code in ("`129`", "`143`"):
        assert any(row[0] == code for row in _table_rows(_text(CONFIGURATION))), code


def test_the_scope_note_has_built_the_mcp_client_and_lists_what_of_it_is_not():
    note = _text(DESIGN / "0001-scope.md").split("## Why")[0]
    items = [line for line in note.splitlines() if line.startswith("- ")]
    assert not [item for item in items if item.startswith("- **MCP client")], (
        "the scope note still lists the MCP client as not built"
    )
    (rest,) = [item for item in items if item.startswith("- **The rest of MCP")]
    for word in ("HTTP", "resources", "prompts", "sampling", "elicitation"):
        assert word in rest, f"the scope note's MCP item does not say that {word} is not built"
    assert "mcp" in COMMANDS
    assert "`/mcp`" not in _text(DESIGN / "0001-scope.md"), (
        "the scope note still says /mcp is absent"
    )


def test_the_mcp_note_records_what_was_left_out():
    text = _said(DESIGN / "0018-mcp-client.md")
    for left_out in (
        "HTTP",
        "Streamable HTTP",
        "Resources, prompts, sampling, elicitation",
        "`list_changed`",
        "is not an MCP server",
    ):
        assert left_out in text, f"0018 does not say that {left_out} was left out"
    assert "the fifteen seconds include the time to end a server" in text.lower()


def test_the_architecture_document_names_every_module_of_the_mcp_package():
    section = _section(_text(ARCHITECTURE), "MCP servers")
    modules = sorted(path.name for path in (SRC / "mcp").glob("*.py") if path.stem != "__init__")
    assert len(modules) >= 7, f"found only {modules}, so the listing of the package is wrong"
    missing = [module for module in modules if f"`mcp/{module}`" not in section]
    assert missing == [], f"the architecture document does not name {missing}"


def test_the_commands_module_no_longer_says_that_mcp_is_absent():
    import nanoclaude.cli.commands as commands

    assert "mcp" in COMMANDS
    assert "``/mcp``" not in (commands.__doc__ or ""), (
        "the commands' docstring still calls /mcp a command that is absent"
    )


# --------------------------------------------------------------------------
# The numbers
# --------------------------------------------------------------------------


def _numbers_table() -> dict[str, str]:
    rows = _table_rows(_section(_text(TESTING), "Numbers"))
    return {row[1].strip("`"): row[2] for row in rows if re.fullmatch(r"`[a-z_.]+`", row[1])}


def _plain_number(text: str) -> float:
    return float(text.replace(",", "").rstrip("%"))


def test_the_numbers_in_the_testing_document_are_the_ones_measure_prints():
    measure = load_script("measure")
    cheap = measure.cheap_metrics()
    live = {
        "tests": cheap["tests"],
        "lines.src": cheap["lines"]["src"],
        "lines.tests": cheap["lines"]["tests"],
        "tools": cheap["tools"],
        "adapters": cheap["adapters"],
    }
    documented = _numbers_table()
    assert set(documented) == {*live, "coverage_percent", "danger_corpus"}, (
        f"the numbers table in docs/testing.md has the keys {sorted(documented)}"
    )
    for key, value in live.items():
        assert _plain_number(documented[key]) == value, (
            f"docs/testing.md says {key} is {documented[key]}; scripts/measure.py finds {value}. "
            "Run python scripts/measure.py and update the Numbers table."
        )
    corpus = cheap["danger_corpus"]
    expected = (
        f"{corpus['missed_by_regex']} of {corpus['dangerous']}"
        if corpus["measured"]
        else "not measured yet"
    )
    assert documented["danger_corpus"] == expected
    # Coverage needs the whole suite to run, so it cannot be recomputed from inside it.
    assert 0 < _plain_number(documented["coverage_percent"]) <= 100


def test_every_figure_has_the_command_that_produced_it():
    rows = _table_rows(_section(_text(TESTING), "Numbers"))
    figures = [row for row in rows if re.fullmatch(r"`[a-z_.]+`", row[1])]
    assert len(figures) == 7
    for row in figures:
        assert "python scripts/measure.py" in row[3], f"{row[1]} has no command"


def test_no_figure_is_quoted_in_the_readme_or_the_guide_outside_the_numbers_table():
    for document in (README, GUIDE):
        quoted = re.findall(
            r"\d[\d,]*(?:\.\d+)?%?\s+(?:tests|lines|tools|adapters|coverage)\b|coverage of \d",
            _text(document),
        )
        assert quoted == [], (
            f"{document.name} quotes {quoted}; such figures belong in the numbers table of "
            "docs/testing.md, which measure.py feeds"
        )
