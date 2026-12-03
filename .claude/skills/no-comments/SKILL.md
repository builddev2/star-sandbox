---
name: no-comments
description: Pre-review comment pass for star-sandbox. Turns comments that state a rule into a test, assertion or lint with a helpful failure message, then deletes the comment; deletes noise comments. Run it on every diff before opening or updating a PR.
---

# no-comments: comments are not enforceable, checks are

A comment cannot fail CI. A comment that says "never X" or "must Y", or that justifies a workaround, is a rule written
where nothing can enforce it, and it goes stale. Turn the rule into something that fails, then delete the comment.

This is a pre-review step: run it on your diff before the PR goes up. It is not a repo-wide purge.

## Steps

1. Scope: the diff against `main` (`git diff origin/main`) including the working tree, or the files named.
2. Spawn the `comment-sicko` agent (`.claude/agents/comment-sicko.md`; pstack's `/no-comments` does the same when installed) on that scope.
   It deletes narration and reports the rest.
3. For each `ENCODE` / `MUST KILL` flag:
   a. If a test or assertion already enforces the rule, **prove it**: break the guarded line and see the named test fail. A test
      that passes with the line broken is not enforcement; treat the rule as unenforced.
   b. If nothing enforces it, add the cheapest check: a test in `tests/`, an assertion in `invariants.check_world`, a type, or a
      lint in `tests/test_comment_policy.py`. The failure message must say which rule was broken, why it matters, and what to do
      instead. Move the *why* from the comment into that message.
   c. Prove the new check bites: violate the rule, run the check, read the message, revert.
   d. Delete the comment.
4. If the comment reveals a surprise in our own code (an ordering quirk, a copied block, a magic value), prefer reshaping the code
   (rename, share one helper, make the bad state unrepresentable) over encoding the surprise.
5. Report: comments deleted, rules encoded (each with its bite proof), reshapes, and any rule left unenforced and why.

## What survives

License headers; `#:` attribute docs that define a public contract; public API docstrings; tool pragmas and shebangs;
rationale for a number or formula (why 0.3 AU, where a constant came from); and irreducible external quirks written as
`# external: <pygame|SDL|numba|numpy|OS>: <what it does and why we cannot change it>`.
Do not add `# external:` to dodge a check: if a test could pin the behaviour, write the test.

## Proof the pass was comment-only

When a pass only deleted comments, prove it. For every modified `.py` file, `ast.dump(ast.parse(old)) == ast.dump(ast.parse(new))`
and the non-comment token streams match. Docstrings are inside the AST, so they are covered.
