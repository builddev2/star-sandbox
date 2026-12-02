#!/usr/bin/env python
"""Read-only preflight for the verify skill.  Changes nothing in the repo.

usage: doctor.py --repo PATH [--out FILE]

Checks, each PASS / WARN / FAIL:
  python       the interpreter running this (verify.sh picks $VERIFY_PY, ./.venv/bin/python, python3)
  deps         pygame (must be pygame-ce), numpy, pytest, hypothesis importable
  sdl-dummy    SDL_VIDEODRIVER=dummy opens a display (pygame.display.get_driver() == "dummy")
  app          src.app.main.App constructs headless and steps one frame
  numba-path   numba imports and src/fastkernels.warm_up() activates the compiled kernels
               (in a child process, so this process stays on whatever path it was given)
  numpy-path   STARSANDBOX_NO_NUMBA=1 gives fastkernels.state == "disabled" (child process)
  numba-cache  src/__pycache__/_jitkernels.*.nbi present (else the first numba run compiles,
               several seconds)
  xvfb         xvfb-run on PATH (optional: only --full uses it)
  git          tree clean apart from untracked files (WARN only: verifying a dirty tree is
               normal mid-task, but the report should say so)
Prints a JSON object last; `paths` lists which kernel paths verify.sh can run.
Exit 1 if any FAIL (missing dep, SDL dummy broken, app cannot start, or neither path works).
"""
import argparse, json, os, shutil, subprocess, sys, tempfile

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"


def child(repo, code, env_extra=None):
    env = dict(os.environ, **(env_extra or {}))
    r = subprocess.run([sys.executable, "-c", code], cwd=repo, env=env,
                       capture_output=True, text=True, timeout=600)
    return r.returncode, (r.stdout + r.stderr).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    repo = os.path.abspath(a.repo)
    checks = []

    def add(name, status, detail):
        checks.append({"check": name, "status": status, "detail": detail})

    add("python", "PASS", "%s (%s)" % (sys.executable, sys.version.split()[0]))
    missing = []
    for mod in ("pygame", "numpy", "pytest", "hypothesis"):
        try:
            __import__(mod)
        except Exception as exc:
            missing.append("%s: %r" % (mod, exc))
    if missing:
        add("deps", "FAIL", "; ".join(missing) + "  -> pip install -r requirements.txt")
    else:
        import pygame
        ce = getattr(pygame, "IS_CE", False)
        add("deps", "PASS" if ce else "FAIL",
            "pygame %s%s" % (pygame.version.ver, "-ce" if ce else " (NOT pygame-ce)"))

    rc, outp = child(repo, "import pygame; pygame.display.init(); print(pygame.display.get_driver())")
    add("sdl-dummy", "PASS" if rc == 0 and outp.splitlines()[-1:] == ["dummy"] else "FAIL",
        outp.splitlines()[-1] if outp else "no output")

    saves = tempfile.mkdtemp(prefix="verify_doctor_saves_")
    rc, outp = child(repo, (
        "import os, sys; os.environ['STARSANDBOX_NO_NUMBA']='1'\n"
        "from src.app.main import App\n"
        "app = App(fullscreen=False, saves_dir=%r); app.step_once()\n"
        "print('app ok', app.ctx.width, app.ctx.height, app.state.dialog.kind)\n") % saves)
    shutil.rmtree(saves, ignore_errors=True)
    add("app", "PASS" if rc == 0 and "app ok" in outp else "FAIL", outp.splitlines()[-1] if outp else "")

    rc, outp = child(repo, "from src import fastkernels as f; print(f.warm_up(timeout=600), f.state, f.load_seconds)")
    numba_ok = rc == 0 and outp.splitlines()[-1:] and outp.splitlines()[-1].startswith("True ready")
    add("numba-path", "PASS" if numba_ok else "WARN",
        (outp.splitlines()[-1] if outp else "") + ("" if numba_ok else "  -> only --no-numba can run"))
    rc, outp = child(repo, "from src import fastkernels as f; print(f.state, f.ACTIVE)",
                     {"STARSANDBOX_NO_NUMBA": "1"})
    numpy_ok = rc == 0 and outp.splitlines()[-1:] == ["disabled False"]
    add("numpy-path", "PASS" if numpy_ok else "FAIL", outp.splitlines()[-1] if outp else "")

    pc = os.path.join(repo, "src", "__pycache__")
    nbi = [f for f in os.listdir(pc) if f.startswith("_jitkernels.") and f.endswith(".nbi")] \
        if os.path.isdir(pc) else []
    add("numba-cache", "PASS" if nbi else "WARN",
        "%d index files" % len(nbi) if nbi else "cold: first numba run compiles (several s)")
    add("xvfb", "PASS" if shutil.which("xvfb-run") else "WARN",
        shutil.which("xvfb-run") or "not installed: --full skips the x11 smoke")

    try:
        st = subprocess.run(["git", "-C", repo, "status", "--porcelain"], capture_output=True,
                            text=True, timeout=30)
        dirty = [l for l in st.stdout.splitlines() if not l.startswith("??")]
        head = subprocess.run(["git", "-C", repo, "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True).stdout.strip()
        if st.returncode != 0:
            add("git", "WARN", "not a git work tree")
        else:
            add("git", "PASS" if not dirty else "WARN",
                "HEAD %s, %d modified tracked file(s)%s" % (head, len(dirty),
                                                          (": " + ", ".join(l[3:] for l in dirty[:6])) if dirty else ""))
    except Exception as exc:
        add("git", "WARN", repr(exc))

    paths = (["numba"] if numba_ok else []) + (["numpy"] if numpy_ok else [])
    fail = any(c["status"] == "FAIL" for c in checks) or not paths
    res = {"repo": repo, "ok": not fail, "paths": paths, "checks": checks}
    for c in checks:
        print("%-12s %-4s %s" % (c["check"], c["status"], c["detail"]))
    print("doctor: %s; kernel paths available: %s" % ("ok" if not fail else "FAIL", ",".join(paths) or "none"))
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
