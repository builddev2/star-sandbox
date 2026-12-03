"""Comments cannot enforce anything, so two kinds of comment are banned outright.

1. Commented-out code. Git history keeps old code; a commented-out line only rots.
2. Escape-hatch markers (HACK, XXX, FIXME, "workaround", "for now", "temporary",
   "do not remove/touch/change"). Each one is a rule or a debt written where nothing
   can check it. Encode the rule as a test, an assertion in ``invariants.check_world``
   or a type, with a failure message that says what to do instead, then delete the
   comment.

The one way to keep such a comment is when the reason is a pygame, SDL, numba, numpy
or OS behaviour we cannot change and no test can pin: write it as
``# external: <dependency>: <why>``. Continuation lines of that block are exempt too.

Always allowed: shebangs, ``#:`` attribute docs, tool pragmas (noqa, type:, pragma, fmt:).
See CLAUDE.md "Comments" and .claude/skills/no-comments/SKILL.md.
"""

import ast
import io
import re
import tokenize
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

MARKER = re.compile(
    r"\b(HACK|XXX|FIXME)\b"
    r"|\bwork[- ]?arounds?\b"
    r"|\bfor now\b"
    r"|\btemporar(y|ily)\b"
    r"|\b(do not|don't|never) (remove|touch|change|delete|edit)\b",
    re.I,
)
PRAGMA = re.compile(r"^#\s*(noqa\b|type:\s*ignore\b|pragma\b|fmt:|pylint:|ruff:|isort:|mypy:|pyright:)", re.I)
EXTERNAL = re.compile(r"^#\s*external:\s*\S", re.I)
CODE_HINT = re.compile(
    r"[=()\[\]]|^\s*(return|import|from|if|for|while|def|class|print|assert|del|raise|elif|else|try|except|with)\b"
)


def python_files():
    roots = [ROOT / "src", ROOT / "tests", ROOT / ".claude"]
    files = [ROOT / "selftest.py"]
    for r in roots:
        files += sorted(p for p in r.rglob("*.py") if "__pycache__" not in p.parts)
    return [f for f in files if f.exists()]


def looks_like_code(body):
    s = body.strip()
    if not s or not CODE_HINT.search(s):
        return False
    candidates = [s]
    if s.endswith(":"):
        candidates.append(s + " pass")
    if re.match(r"^(elif|else|except|finally)\b", s):
        candidates.append("if 1:\n pass\n" + s + (" pass" if s.endswith(":") else ""))
    for c in candidates:
        try:
            tree = ast.parse(c)
        except SyntaxError:
            continue
        # A lone non-call expression is prose that happens to parse ("(w, h, 3)", "n == 1").
        if len(tree.body) == 1 and isinstance(tree.body[0], ast.Expr) and not isinstance(
            tree.body[0].value, (ast.Call, ast.Await, ast.Yield, ast.YieldFrom)
        ):
            return False
        return True
    return False


def violations(source):
    """(line, comment, reason) for every banned comment in ``source``."""
    comments = {
        t.start[0]: (t.string, t.line.strip().startswith("#"))
        for t in tokenize.generate_tokens(io.StringIO(source).readline)
        if t.type == tokenize.COMMENT
    }

    def in_external_block(line):
        line -= 1
        while line in comments and comments[line][1]:
            if EXTERNAL.match(comments[line][0].strip()):
                return True
            line -= 1
        return False

    found = []
    for line, (text, _) in sorted(comments.items()):
        s = text.strip()
        if s.startswith("#!") or s.startswith("#:") or PRAGMA.match(s) or EXTERNAL.match(s):
            continue
        if in_external_block(line):
            continue
        body = s.lstrip("#")
        if looks_like_code(body):
            found.append((line, s, "commented-out code: delete it; git history keeps the old version"))
            continue
        m = MARKER.search(body)
        if m:
            found.append((line, s, (
                f"escape-hatch marker {m.group(0)!r}: a comment cannot enforce a rule or track a debt. "
                "Fix the root cause, or encode the rule as a test/assertion/type whose failure message says "
                "what to do instead, then delete the comment. Only a pygame/SDL/numba/numpy/OS behaviour we "
                "cannot change may stay, written as '# external: <dependency>: <why>'"
            )))
    return found


def test_no_commented_out_code_or_escape_hatch_comments():
    problems = []
    for path in python_files():
        for line, text, reason in violations(path.read_text()):
            problems.append(f"{path.relative_to(ROOT)}:{line}: {text[:100]}\n    {reason}")
    assert not problems, "banned comments (see tests/test_comment_policy.py docstring):\n" + "\n".join(problems)


@pytest.mark.parametrize("src", [
    "x = 1\n# x = 2\n",
    "# return total\n",
    "def f():\n    pass  # HACK: skip the check\n",
    "# workaround for the merge order, for now\n",
    "# do not remove this line\n",
    "# temporary until the integrator is fixed\n",
])
def test_the_policy_flags_what_it_bans(src):
    assert violations(src), f"policy failed to flag: {src!r}"


@pytest.mark.parametrize("src", [
    "#!/usr/bin/env python3\n",
    "#: Solar masses, or None to derive from the material's real density.\n",
    "import os  # noqa: F401\n",
    "# external: SDL: the dummy driver refuses a vsync renderer,\n# so this is a workaround we cannot remove.\n",
    "# 0.3 AU so the contact happens on frame 2\n",
    "# Radius (AU) of the haze band.\n",
])
def test_the_policy_allows_its_exceptions(src):
    assert not violations(src), f"policy wrongly flagged: {src!r}"
