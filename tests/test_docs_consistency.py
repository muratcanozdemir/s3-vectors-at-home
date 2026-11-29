"""The docs against the code: what can be checked mechanically.

The doc examples (scripts/run_doc_examples.py) prove the examples still
run. These catch the other kind of drift: a setting, metric, command or
flag added to the code but never documented, or documented and since
removed. What needs reading, such as claims, sample outputs and version
numbers, is the release checklist in docs/development.md.
"""

import argparse
import re
from pathlib import Path

import pytest

from s3_vectors_at_home import cli

ROOT = Path(__file__).resolve().parent.parent
DOCS = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
CODE = [*ROOT.glob("vectorstore/*.py"), *ROOT.glob("api/*.py"), *ROOT.glob("s3_vectors_at_home/*.py"),
        ROOT / "Dockerfile", ROOT / "compose.yaml"]


def _text(paths) -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in paths)


def _env_vars(text: str) -> set[str]:
    return set(re.findall(r"\bS3VAH_[A-Z0-9_]*[A-Z0-9]\b", text))


def test_every_setting_is_documented_and_every_documented_one_exists():
    in_code, in_docs = _env_vars(_text(CODE)), _env_vars(_text(DOCS))
    assert sorted(in_code - in_docs) == [], "settings the code reads that the docs don't mention"
    assert sorted(in_docs - in_code) == [], "settings the docs mention that the code doesn't read"


def test_every_metric_is_in_the_metrics_table():
    defined = set(re.findall(r'^\w+ = (?:Counter|Gauge|Histogram)\(\s*"(s3vah_\w+)"',
                             (ROOT / "vectorstore/metrics.py").read_text(), re.MULTILINE))
    assert len(defined) > 10  # the pattern still finds them
    ops = (ROOT / "docs/operations.md").read_text()
    table = ops[ops.index("## Metrics"):ops.index("## Logs")]
    documented = set(re.findall(r"`(s3vah_\w+)`", table))
    assert sorted(defined - documented) == [], "metrics missing from docs/operations.md#metrics"
    assert sorted(documented - defined) == [], "metrics documented that don't exist"


def _commands(parser: argparse.ArgumentParser, path=()) -> dict[tuple, argparse.ArgumentParser]:
    """{("indexes", "create"): its parser, ...}, every command and subcommand."""
    out = {path: parser}
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, sub in action.choices.items():
                out.update(_commands(sub, (*path, name)))
    return out


COMMANDS = _commands(cli.build_parser())


def _flags(parser) -> set[str]:
    return {o for a in parser._actions for o in a.option_strings} - {"-h", "--help"}


def test_every_cli_command_and_option_is_in_the_cli_docs():
    page = (ROOT / "docs/cli.md").read_text()
    for path, parser in COMMANDS.items():
        if not path or _commands(parser, path).keys() - {path}:
            continue  # the root, and groups such as `indexes`: their subcommands are checked
        assert re.search(rf"\b{re.escape(' '.join(path))}\b", page), f"`{' '.join(path)}` isn't in docs/cli.md"
        for flag in _flags(parser):
            assert re.search(rf"(?<![\w-]){re.escape(flag)}(?![\w-])", page), \
                f"`{' '.join(path)} {flag}` isn't in docs/cli.md"


def _cli_calls(text: str):
    """(command words, flags) of every `s3-vectors-cli ...` written in the docs."""
    for line in text.replace("\\\n", " ").splitlines():
        for call in re.findall(r"s3-vectors-cli((?: [^`|;&>]+)?)", line):
            words = call.split()
            path = []
            while words and not words[0].startswith("-") and (*path, words[0]) in COMMANDS:
                path.append(words.pop(0))
            yield tuple(path), [w.split("=")[0] for w in words if re.fullmatch(r"--[a-z][a-z0-9-]*(=.*)?", w)]


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_documented_cli_calls_use_real_commands_and_flags(doc):
    for path, flags in _cli_calls(doc.read_text()):
        if not path:
            continue  # `s3-vectors-cli` on its own, or prose about it
        unknown = set(flags) - _flags(COMMANDS[path])
        assert not unknown, f"{doc.name}: `s3-vectors-cli {' '.join(path)}` has no {sorted(unknown)}"
