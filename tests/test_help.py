"""The rendered help of every command keeps the table names in brackets
([tracks], [[tempo]]) that its source text mentions."""

from __future__ import annotations

import re

import typer
from typer.testing import CliRunner

from flight_replay.cli import app

runner = CliRunner()
TABLE = re.compile(r"\[\[?[a-z_][a-z_.]*\]?\]")
EMPTY = re.compile(r"\(\s*\)|\[\s*\]|\(\s*,|,\s*,|,\s*\)|\s\s\(\s")


def _commands(cmd, path: list[str]):
    yield path, cmd
    if hasattr(cmd, "commands"):  # a group
        for name, sub in cmd.commands.items():
            if not sub.hidden:
                yield from _commands(sub, [*path, name])


def _source_text(cmd) -> str:
    parts = [cmd.help or "", cmd.short_help or ""]
    parts += [getattr(p, "help", None) or "" for p in cmd.params]
    return "\n".join(parts)


def test_help_keeps_bracketed_names_and_has_no_empty_brackets():
    root = typer.main.get_command(app)
    seen = 0
    for path, cmd in _commands(root, []):
        r = runner.invoke(app, [*path, "--help"], terminal_width=200)
        assert r.exit_code == 0, (path, r.output)
        text = " ".join(r.output.split())  # undo the wrapping
        assert not EMPTY.search(text), (path, EMPTY.search(text).group(), text)
        for name in set(TABLE.findall(_source_text(cmd))):
            assert name in text, (path, name)
            seen += 1
        # a group lists its commands' one-line help: their names must survive too
        if hasattr(cmd, "commands"):
            for sub in cmd.commands.values():
                if not sub.hidden:
                    first = sub.get_short_help_str(limit=150)
                    for name in set(TABLE.findall(first)):
                        assert name in text, (path, sub.name, name)
    assert seen >= 5  # the test reads what it should
