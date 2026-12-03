"""The physics layer must stay headless.

If a physics module ever imports pygame, the orbital mechanics stop being
testable without a display and the whole test suite becomes hostage to SDL.
This test is the enforcement.
"""

import importlib
import re
import subprocess
import sys

PHYSICS_MODULES = [
    "src.units", "src.body", "src.materials", "src.world",
    "src.integrator", "src.orbits", "src.scenarios",
    "src.collisions", "src.destruction", "src.thermal", "src.sim", "src.edits",
    "src.maneuver", "src.save", "src.measure", "src.kinds", "src.invariants",
]


def test_physics_layer_never_imports_pygame():
    # Run in a subprocess so an earlier test importing pygame cannot mask this.
    code = (
        "import sys;"
        "mods=%r;"
        "[__import__(m) for m in mods];"
        "assert 'pygame' not in sys.modules, sorted(sys.modules)"
    ) % (PHYSICS_MODULES,)
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_every_physics_module_imports():
    for name in PHYSICS_MODULES:
        importlib.import_module(name)


def test_nothing_calls_from_display_module():
    """``pygame.Window.from_display_module()`` hands back an object that
    destroys the real window when it is garbage-collected; the program then
    segfaults some frames later, far from the call that did it.

    Checked as an actual call, not a text search: ``src/app/config.py``'s own
    module docstring names the method to document why it is forbidden, which
    a plain substring search would misreport as an offender.
    """
    import ast
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[1] / "src"
    offenders = []
    for path in root.rglob("*.py"):
        if "from_display_module" not in path.read_text():
            continue
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "from_display_module"):
                offenders.append(path)
    assert offenders == []


def test_nothing_starts_every_pygame_subsystem():
    """The sandbox has no sound, and ``pygame.init()`` starts the mixer, whose
    CoreAudio init can stall boot for fifteen seconds on a machine whose audio
    device is in a bad state.  Checked as a call over all of ``src/`` so that
    ``probe()``, which no test boots, is held to it as well as ``App``."""
    import ast
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[1] / "src"
    offenders = []
    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and (node.func.value.id, node.func.attr) == ("pygame", "init")):
                offenders.append("%s:%d" % (path.relative_to(root.parent), node.lineno))
    assert offenders == [], (
        "%s call pygame.init(): that starts the mixer, which can stall boot for "
        "15 s on a bad audio device and nothing here plays sound; call "
        "pygame.display.init() and pygame.font.init() instead" % ", ".join(offenders))


#: The edits.py functions that write a body's physical state.  Locks are not
#: here: a lock changes nothing the explain panel compares.
_EDIT_WRITERS = re.compile(r"^(set_\w+|collapse|cycle_material)$")


def _calls(func):
    """(position, kind, name) for each call in ``func`` that this lint cares about."""
    import ast
    found = []
    for node in ast.walk(func):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        attr, owner = node.func.attr, node.func.value
        where = (node.lineno, node.col_offset)
        if isinstance(owner, ast.Name) and owner.id == "edits" and _EDIT_WRITERS.match(attr):
            found.append((where, "write", attr))
        elif isinstance(owner, ast.Attribute) and owner.attr == "explain" \
                and attr in ("note", "record"):
            found.append((where, attr, attr))
        elif attr in ("refresh", "advance"):
            found.append((where, "moves", attr))
    return sorted(found)


def test_every_edit_is_noted_before_and_recorded_straight_after():
    """The explain panel diffs a baseline taken by ExplainRecorder.note against
    the world frozen by .record.  A write path that skips note is never
    reported; one that records late (after sim.refresh or this frame's
    sim.advance) reports a world the physics has already relaxed."""
    import ast
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[1] / "src" / "app"
    problems = []
    for path in sorted(root.glob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        for func in ast.walk(tree):
            if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            calls = _calls(func)
            writes = [c for c in calls if c[1] == "write"]
            if not writes:
                continue
            name = "%s:%d %s()" % (path.name, func.lineno, func.name)
            first, last = writes[0][0], writes[-1][0]
            if not any(c[1] == "note" and c[0] < first for c in calls):
                problems.append("%s calls edits.%s without state.explain.note(...) "
                                "before it" % (name, writes[0][2]))
            after = [c for c in calls if c[0] > last and c[1] in ("record", "moves")]
            if not after or after[0][1] != "record":
                problems.append("%s does not call state.explain.record(world) straight "
                                "after edits.%s (next: %s)"
                                % (name, writes[-1][2], after[0][2] if after else "nothing"))
    assert problems == [], (
        "a write path skips the explain recorder -- %s.  Call "
        "state.explain.note(world, body_id, field, now_ms) before the edits.* write "
        "and state.explain.record(world) immediately after it, before sim.refresh() "
        "and before this frame's sim.advance(), or the explain panel misses or "
        "misreports the edit" % "; ".join(problems))


def _attribute_uses(attrs):
    """(path relative to the repo, enclosing qualname, line, attr) of every
    ``x.<attr>`` or bare ``<attr>`` reference under src/ -- code only, so a
    docstring naming the attribute is not a use."""
    import ast
    import pathlib
    repo = pathlib.Path(__file__).resolve().parents[1]
    uses = []
    for path in sorted((repo / "src").rglob("*.py")):
        text = path.read_text()
        if not any(a in text for a in attrs):
            continue
        rel = path.relative_to(repo).as_posix()

        def walk(node, scope):
            for child in ast.iter_child_nodes(node):
                inner = scope
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    inner = scope + [child.name]
                name = (child.attr if isinstance(child, ast.Attribute)
                        else child.id if isinstance(child, ast.Name) else None)
                if name in attrs:
                    uses.append((rel, ".".join(scope), child.lineno, name))
                walk(child, inner)
        walk(ast.parse(text, filename=str(path)), [])
    return uses


#: Where World.contact_radius may appear, and why.  Everything else must use
#: the true ``radius``.
CONTACT_RADIUS_USERS = {
    ("src/collisions.py", "find_collisions"): "the did-they-touch test: its one reader",
    ("src/sim.py", "Simulation.advance"): "hands it to run_substeps' compiled touch test",
    ("src/world.py", "World.__init__"): "storage",
    ("src/world.py", "World.add"): "storage",
    ("src/world.py", "World.remove"): "storage (swap-remove)",
    ("src/kinds.py", "assign"): "resets it to the true radius",
    ("src/invariants.py", "check_world"): "checks it never sits below radius",
    ("src/app/main.py", "App.step_once"): "refreshes it from what is drawn",
}


def test_only_the_touch_test_reads_contact_radius():
    stray = [u for u in _attribute_uses({"contact_radius"})
             if (u[0], u[1]) not in CONTACT_RADIUS_USERS]
    assert stray == [], (
        "World.contact_radius used at %s: it is the *drawn* touch radius, and only "
        "find_collisions' did-these-two-touch test may read it. Any outcome "
        "(energy, fragment count, tides, heat) must use the true world.radius, or "
        "a black hole drawn at its apparent size would collide and heat like a "
        "star. Use world.radius; if this really is a new touch test, add it to "
        "CONTACT_RADIUS_USERS with its reason." % (["%s:%d %s" % (p, ln, q or "<module>")
                                                   for p, q, ln, _ in stray],))


def test_physics_never_reads_a_drawn_size():
    stray = [u for u in _attribute_uses({"apparent_radius", "craft_apparent_radius"})
             if not u[0].startswith("src/render/")]
    assert stray == [], (
        "units.apparent_radius/craft_apparent_radius used outside src/render/ at %s: "
        "they are a drawn size (a black hole's or a craft's visible disc), not a "
        "physical one, and physics must never read them. Use world.radius for "
        "physics, or render/scale.visual_radii in drawing code."
        % (["%s:%d %s" % (p, ln, q or "<module>") for p, q, ln, _ in stray],))
