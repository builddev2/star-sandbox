#!/usr/bin/env python
"""Scripted user flows through the real event path (pygame events + App.step_once).

usage: functional.py --repo PATH --out FILE --saves DIR   (DIR is wiped and used as the slot folder)

Kernel path: numba unless STARSANDBOX_NO_NUMBA=1; chosen before the App exists (_harness.select_kernels)
and re-checked at the end, so a compiled kernel that raised mid-run (silent numpy fallback) fails the run.

Determinism: virtual clock (16 ms per frame for clock.tick AND pygame.time.get_ticks) and an
unlimited physics budget, so two runs of the same tree produce identical observations.
Between flows the app is put back to a known state directly (scenario, reset, camera home,
default speed, Look tool) -- that setup is NOT part of the flow; the flows themselves only
post KEYDOWN/KEYUP/MOUSEMOTION/MOUSEBUTTONDOWN/MOUSEBUTTONUP events and step frames.
Each flow asserts its expected outcome; failures are recorded per flow and exit code is 1.
"""
import argparse, json, os, shutil, sys, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _harness as H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--saves", required=True, help="scratch slot folder; never the repo's saves/")
    a = ap.parse_args()
    H.use_repo(a.repo)
    import numpy as np
    import pygame
    from src import invariants
    from src.app import state as S, tools as T, ui as U

    shutil.rmtree(a.saves, ignore_errors=True)
    os.makedirs(a.saves)
    app = H.make_app(saves_dir=a.saves, deterministic=True)
    st = lambda: app.state
    world = lambda: app.state.sim.world
    snap = lambda: H.snapshot(app)
    flows = {}

    def home(scenario="solar_system"):
        s = app.state
        s.set_tool(T.SelectTool)
        while s.scenario != scenario:
            s.cycle_scenario()
        s.reset()
        s.effects.clear()
        s.camera.reset_view()
        s.time_index = S.DEFAULT_TIME_INDEX
        s.sim.paused = False
        s.view.real_size = False
        s.show_body_list = True
        s.body_list_offset = 0
        H.REC.reset()
        H.step(app, 1)

    def flow(name, setup=True):
        def deco(fn):
            obs = {}
            try:
                if setup:
                    home()
                fn(obs)
                invariants.check_world(world())
                assert snap()["finite"], "non-finite state"
                flows[name] = {"ok": True, "obs": obs}
            except Exception:
                flows[name] = {"ok": False, "obs": obs, "error": traceback.format_exc()}
            return fn
        return deco

    def index_by_name(name):
        for i, b in enumerate(world().bodies[:world().n]):
            if b.name == name:
                return i
        raise AssertionError("no body named %s" % name)

    def select_from_list(name):
        """Open the Bodies list (B) if needed and click the row -- as a user."""
        bid = world().bodies[index_by_name(name)].id
        if not st().show_body_list:
            H.key(app, pygame.K_b)
        for _ in range(40):
            if H.find_control(app, "select.body", payload=bid) is not None:
                break
            H.click_control(app, "list.scroll", payload=1)
        H.click_control(app, "select.body", payload=bid)
        assert st().selected_id == bid, "list click did not select %s" % name
        return bid

    def bodies_brief():
        w = world()
        return [{"id": int(b.id), "name": b.name, "kind": b.kind} for b in w.bodies[:w.n]]

    # --- boot: the start menu -----------------------------------------------------
    @flow("start_menu_new", setup=False)
    def _(o):
        o["before"] = snap()
        assert st().dialog is not None and st().dialog.kind == S.DIALOG_START
        H.click_control(app, "start.new")
        o["after"] = snap()
        assert st().dialog is None and not st().sim.paused

    # --- tools --------------------------------------------------------------------
    @flow("tools_by_hotkey")
    def _(o):
        seq = []
        for k, cls in T.TOOLS.items():
            H.key(app, pygame.K_1)              # back to Look: Throw eats 2..6 as presets
            H.key(app, k)
            seq.append([pygame.key.name(k), st().tool_name])
            assert st().tool_name == cls.name, (k, st().tool_name)
        # Inside Throw the number keys pick presets, not tools.
        H.key(app, pygame.K_1); H.key(app, pygame.K_2); H.key(app, pygame.K_3)
        o["throw_then_3"] = [st().tool_name, st().tool.preset_index]
        assert st().tool_name == "Throw" and st().tool.preset_index == 2
        o["sequence"] = seq

    @flow("tools_by_button")
    def _(o):
        seq = []
        for cid, label, _icon, _key, _tip in U.TOOL_BUTTONS:
            H.click_control(app, cid)
            seq.append([cid, st().tool_name])
            assert st().tool_name == label, (cid, st().tool_name)
        o["sequence"] = seq
        o["after"] = snap()

    # --- throw --------------------------------------------------------------------
    @flow("throw_body")
    def _(o):
        H.key(app, pygame.K_2)
        sun = H.body_screen(app, 0)
        n0 = world().n
        p = (sun[0] - 120, sun[1] + 90)
        assert not app.ui.blocks((int(p[0]), int(p[1])))
        H.drag(app, p, (p[0] + 20, p[1] - 30))
        w = world()
        assert w.n == n0 + 1, "throw did not add a body"
        new = w.bodies[w.n - 1]
        assert new.name == "Asteroid" and st().selected_id == new.id
        o["new_body"] = {"name": new.name, "kind": new.kind, "pos": w.pos[w.n - 1].tolist(),
                         "vel": w.vel[w.n - 1].tolist(), "mass": float(w.mass[w.n - 1])}
        H.click_control(app, "throw.preset", payload=3)       # Gas giant via its button
        H.drag(app, (p[0] + 60, p[1]), (p[0] + 60, p[1] - 25))
        assert world().n == n0 + 2 and world().bodies[world().n - 1].name == "Gas giant"
        H.step(app, 30)
        o["after"] = snap()

    # --- fly a craft ----------------------------------------------------------------
    @flow("fly_craft")
    def _(o):
        select_from_list("Earth")
        H.key(app, pygame.K_4)
        assert st().tool_name == "Fly"
        n0 = world().n
        H.click_control(app, "fly.launch")
        w = world()
        crafts = [b for b in w.bodies[:w.n] if b.kind == "craft"]
        assert w.n == n0 + 1 and len(crafts) == 1, "no craft launched"
        craft = crafts[0]
        o["craft_launched"] = {"name": craft.name, "fuel_dv": float(craft.fuel_dv)}
        for _ in range(3):
            H.click_control(app, "fly.prograde", payload=1)
        o["plan_after_prograde"] = repr(craft.plan)
        assert craft.plan, "prograde steppers made no plan"
        H.key(app, pygame.K_UP)                                     # row: when -> prograde etc.
        H.key(app, pygame.K_RIGHT)
        o["plan_after_keys"] = repr(craft.plan)
        i = w.index_of(craft.id)
        v0 = w.vel[i].copy()
        H.step(app, 240)                                            # let the burn fire
        i = w.index_of(craft.id)
        o["fuel_after"] = float(craft.fuel_dv)
        o["plan_after"] = repr(craft.plan)
        o["craft_vel_change"] = (w.vel[i] - v0).tolist()
        o["after"] = snap()

    # --- edit -----------------------------------------------------------------------
    @flow("edit_field")
    def _(o):
        bid = select_from_list("Mars")
        H.key(app, pygame.K_3)
        i = world().index_of(bid)
        m0 = float(world().mass[i])
        H.click_control(app, "edit.step", payload=("mass", 3))      # the + button
        m1 = float(world().mass[world().index_of(bid)])
        H.key(app, pygame.K_RIGHT)                                  # Left/Right on the picked row
        m2 = float(world().mass[world().index_of(bid)])
        o["mass"] = [m0, m1, m2]
        assert m2 > m1 > m0, "mass did not increase"
        o["explain_report"] = None if st().explain.report is None else repr(st().explain.report)[:300]
        H.step(app, 40)                                             # let the edit burst settle
        o["after"] = snap()

    # --- delete ---------------------------------------------------------------------
    @flow("delete_body")
    def _(o):
        bid = select_from_list("Jupiter")
        n0 = world().n
        H.click_control(app, "body.delete")
        assert world().n == n0 - 1 and world().index_of(bid) is None
        bid2 = select_from_list("Saturn")
        H.key(app, pygame.K_DELETE)
        assert world().n == n0 - 2 and world().index_of(bid2) is None
        o["after"] = snap()

    # --- measure --------------------------------------------------------------------
    @flow("measure")
    def _(o):
        H.key(app, pygame.K_5)
        app.state.show_body_list = False; H.step(app, 1)
        iso = H.isolated_bodies(app)
        assert len(iso) >= 2, "need two clickable bodies, have %s" % iso
        a_i, b_i = iso[0], iso[-1]
        a_id, b_id = world().bodies[a_i].id, world().bodies[b_i].id
        H.click(app, H.body_screen(app, a_i))
        assert st().selected_id == a_id, "click did not select body A"
        H.key(app, pygame.K_x)
        H.click(app, H.body_screen(app, world().index_of(b_id)))
        assert st().tool.target_id == b_id, "X+click did not lock body B"
        lines = [t for t, _c in st().tool.readout_lines(st())]
        assert any(t.startswith("Apart") for t in lines), lines
        H.key(app, pygame.K_p)                                       # time an orbit
        H.step(app, 60)
        o["pair"] = [world().bodies[world().index_of(a_id)].name, world().bodies[world().index_of(b_id)].name]
        o["readout"] = [t for t, _c in st().tool.readout_lines(st())]
        o["timer_running"] = st().period_timer is not None
        o["after"] = snap()

    # --- merge (slow) and disruption (fast) -------------------------------------------
    @flow("merge_slow")
    def _(o):
        H.key(app, pygame.K_2); H.key(app, pygame.K_4)              # Throw, Gas giant
        p = (app.ctx.width * 0.78, app.ctx.height * 0.62)
        assert not app.ui.blocks((int(p[0]), int(p[1])))
        H.click(app, p)                                              # gas giant at rest
        H.click_control(app, "throw.preset", payload=0)              # Asteroid
        q = (p[0] + 10, p[1])
        H.drag(app, q, (q[0] - 20, q[1]))                            # lobbed slowly at it
        n0 = world().n; m0 = float(np.sum(world().mass[:n0]))
        H.REC.reset()
        for f in range(600):
            H.step(app, 1)
            if H.REC.outcomes:
                break
        o["frames_to_impact"] = f
        o["outcomes"] = list(H.REC.outcomes)
        o["n"] = [n0, world().n]
        o["mass_conserved_rel"] = abs(float(np.sum(world().mass[:world().n])) - m0) / m0
        assert H.REC.outcomes == ["accrete"] and world().n == n0 - 1, (H.REC.outcomes, n0, world().n)
        assert o["mass_conserved_rel"] < 1e-12
        o["after"] = snap()

    @flow("disrupt_fast")
    def _(o):
        H.key(app, pygame.K_2); H.key(app, pygame.K_2)              # Throw, Rocky planet
        sun = H.body_screen(app, 0)
        p = (sun[0] + 150, sun[1])                                   # on the Sun's axis: head-on stays head-on
        H.click(app, p)
        q = (p[0] + 40, p[1])
        H.drag(app, q, (q[0] - 300, q[1]))                           # fast, straight at it
        n0 = world().n
        H.REC.reset()
        for f in range(300):
            H.step(app, 1)
            if "disrupt" in H.REC.outcomes:
                break
        H.step(app, 5)
        o["frames_to_impact"] = f
        o["outcomes"] = list(H.REC.outcomes)
        o["n"] = [n0, world().n]
        o["after"] = snap()
        assert "disrupt" in H.REC.outcomes and o["after"]["kinds"].get("debris", 0) > 0

    @flow("black_hole_scenario")
    def _(o):
        guard = 0
        while st().scenario != "black_hole":
            H.click_control(app, "scenario.cycle"); guard += 1
            assert guard <= len(S.SCENARIOS)
        H.click_control(app, "sim.reset")
        o["start"] = snap()
        H.REC.reset()
        H.step(app, 300)
        o["outcomes"] = list(H.REC.outcomes)
        o["events"] = H.REC.events
        o["after"] = snap()
        assert "swallow" in H.REC.outcomes and world().n < o["start"]["n"]

    # --- time -----------------------------------------------------------------------
    @flow("time_speed")
    def _(o):
        seq = [st().time_index]
        H.key(app, pygame.K_RIGHTBRACKET); seq.append(st().time_index)
        H.key(app, pygame.K_RIGHTBRACKET); seq.append(st().time_index)
        H.key(app, pygame.K_LEFTBRACKET); seq.append(st().time_index)
        H.click_control(app, "time.faster"); seq.append(st().time_index)
        H.click_control(app, "time.slower"); seq.append(st().time_index)
        H.click_control(app, "time.slower"); seq.append(st().time_index)
        for _ in range(15):
            H.key(app, pygame.K_RIGHTBRACKET)
        seq.append(st().time_index)
        for _ in range(15):
            H.key(app, pygame.K_LEFTBRACKET)
        seq.append(st().time_index)
        o["sequence"] = seq
        d = S.DEFAULT_TIME_INDEX
        assert seq == [d, d + 1, d + 2, d + 1, d + 2, d + 1, d, len(S.TIME_SCALES) - 1, 0], seq
        t0 = world().time
        H.step(app, 10)
        o["days_10_frames_at_slowest"] = world().time - t0
        o["after"] = snap()

    @flow("pause_unpause")
    def _(o):
        H.key(app, pygame.K_SPACE)
        assert st().sim.paused
        t0 = world().time
        H.step(app, 20)
        o["advanced_while_paused"] = world().time - t0
        assert world().time == t0
        H.click_control(app, "time.pause")                           # the Play button
        assert not st().sim.paused
        H.step(app, 20)
        o["advanced_after_play"] = world().time - t0
        assert world().time > t0
        o["after"] = snap()

    # --- save / load ----------------------------------------------------------------
    def body_records():
        """Every per-body attribute a save should carry, read straight off the world --
        independent of save.to_data, so a field the saver drops shows up here."""
        w = world()
        out = {}
        for i in range(w.n):
            b = w.bodies[i]
            out[str(b.id)] = {
                "name": b.name, "kind": b.kind, "material": b.material.key, "look": b.look,
                "rings": bool(b.rings), "spin": float(b.spin), "disk": float(b.disk),
                "seed": int(b.seed), "born_day": float(b.born_day), "event_id": int(b.event_id),
                "no_collide_until": float(b.no_collide_until),
                "locked_fields": sorted(b.locked_fields), "fuel_dv": float(b.fuel_dv),
                "plan": repr(b.plan), "temperature": float(w.temperature[i]),
                "radius": float(w.radius[i])}
        return out

    def session_view():
        s = st()
        return {"scenario": s.scenario, "time_index": s.time_index,
                "show_trails": s.view.show_trails, "real_size": s.view.real_size,
                "show_labels": s.view.show_labels, "explain": s.explain.enabled,
                "show_body_list": s.show_body_list, "selected_id": s.selected_id,
                "follow_id": s.camera.follow_id}

    @flow("save_load")
    def _(o):
        from src import save as save_mod
        H.step(app, 25)
        # Non-default view settings, by key, so the session half of the save is exercised too.
        H.key(app, pygame.K_t); H.key(app, pygame.K_l); H.key(app, pygame.K_RIGHTBRACKET)
        select_from_list("Mars")
        # Pause first: a save made running loads running, and the frame that handles the
        # Load click would then advance physics before we could compare.
        H.key(app, pygame.K_SPACE)
        H.key(app, pygame.K_s)
        assert st().dialog is not None and st().dialog.kind == S.DIALOG_SAVES
        saved_world = (world().n, world().pos[:world().n].copy(), world().vel[:world().n].copy(),
                       world().mass[:world().n].copy(), world().time)
        saved_bodies, saved_view = body_records(), session_view()
        H.click_control(app, "slot.save", payload=1)
        files = sorted(os.listdir(a.saves))
        o["files"] = files
        assert files, "nothing written"
        H.key(app, pygame.K_ESCAPE)
        assert st().dialog is None
        H.key(app, pygame.K_SPACE)                                    # run again
        H.key(app, pygame.K_t); H.key(app, pygame.K_l); H.key(app, pygame.K_LEFTBRACKET)
        H.key(app, pygame.K_2)
        sun = H.body_screen(app, 0)
        H.drag(app, (sun[0] - 120, sun[1] + 90), (sun[0] - 100, sun[1] + 60))   # change the world
        H.step(app, 30)
        assert world().n == saved_world[0] + 1
        H.key(app, pygame.K_s)
        H.click_control(app, "slot.load", payload=1)
        assert st().dialog is None, "load did not close the dialog"
        o["paused_after_load"] = st().sim.paused
        w = world()
        o["n_saved_loaded"] = [saved_world[0], w.n]
        o["time_saved_loaded"] = [saved_world[4], w.time]
        o["pos_equal"] = bool(w.n == saved_world[0] and np.array_equal(w.pos[:w.n], saved_world[1]))
        o["vel_equal"] = bool(w.n == saved_world[0] and np.array_equal(w.vel[:w.n], saved_world[2]))
        o["mass_equal"] = bool(w.n == saved_world[0] and np.array_equal(w.mass[:w.n], saved_world[3]))
        assert o["pos_equal"] and o["vel_equal"] and o["mass_equal"] and w.time == saved_world[4]
        # every body attribute and the view settings come back as they were when saved
        got_bodies, got_view = body_records(), session_view()
        body_diffs = ["%s.%s: %r -> %r" % (bid, k, v, got_bodies.get(bid, {}).get(k, "<missing>"))
                      for bid, rec in sorted(saved_bodies.items()) for k, v in sorted(rec.items())
                      if got_bodies.get(bid, {}).get(k, "<missing>") != v]
        body_diffs += ["extra body %s" % bid for bid in sorted(set(got_bodies) - set(saved_bodies))]
        view_diffs = ["%s: %r -> %r" % (k, v, got_view[k]) for k, v in saved_view.items() if got_view[k] != v]
        o["saved_view"] = saved_view
        o["body_attr_diffs"] = body_diffs[:20]
        o["view_diffs"] = view_diffs
        assert not body_diffs, "loaded bodies differ from saved: %s" % body_diffs[:5]
        assert not view_diffs, "loaded view differs from saved: %s" % view_diffs
        # file round trip: re-serialise the loaded state and compare with the file (minus timestamp)
        disk = app.store.read(1)
        again = save_mod.to_data(w, st()._session(), disk.get("name"), st().scenario_label)
        strip = lambda d: {k: v for k, v in d.items() if k not in ("saved_at",)}
        o["file_roundtrip_equal"] = json.dumps(strip(disk), sort_keys=True, default=str) == \
            json.dumps(strip(again), sort_keys=True, default=str)
        if not o["file_roundtrip_equal"]:
            o["file_keys"] = sorted(disk)
        assert o["file_roundtrip_equal"], "re-serialised loaded state differs from the file"
        o["after"] = snap()

    @flow("undo")
    def _(o):
        ids = {c.id for c in app.ui.controls}
        o["present"] = any("undo" in c for c in ids) or hasattr(st(), "undo")
        o["note"] = "the game has no undo (main 0aa4077); recorded so a branch adding one shows up as a diff"

    # --- scenarios / restart / quit -------------------------------------------------
    @flow("cycle_scenarios")
    def _(o):
        seq = []
        for _ in range(len(S.SCENARIOS)):
            H.click_control(app, "scenario.cycle")
            H.click_control(app, "sim.reset")
            seq.append([st().scenario, world().n, sorted(b.name for b in world().bodies[:world().n])])
        o["sequence"] = seq
        assert [s for s, _n, _b in seq] == list(S.SCENARIOS[1:]) + list(S.SCENARIOS[:1])

    @flow("restart_f5")
    def _(o):
        n0 = world().n
        names0 = sorted(b.name for b in world().bodies[:n0])
        H.key(app, pygame.K_2)
        sun = H.body_screen(app, 0)
        H.drag(app, (sun[0] - 120, sun[1] + 90), (sun[0] - 100, sun[1] + 60))
        H.step(app, 30)
        assert world().n == n0 + 1 and world().time > 0
        H.key(app, pygame.K_F5)
        o["after"] = snap()
        assert world().n == n0 and sorted(b.name for b in world().bodies[:n0]) == names0
        # exactly one frame of physics after the reset (the frame that handled F5)
        assert abs(world().time - st().days_per_second * H.FRAME_MS / 1000) < 1e-12, world().time

    # --- view and display (runs before quit: window/fullscreen move every screen position) --
    @flow("view_controls")
    def _(o):
        s, v, cam = st(), st().view, st().camera
        toggles = {}
        for cid, get, k in (("view.trails", lambda: v.show_trails, pygame.K_t),
                            ("view.labels", lambda: v.show_labels, pygame.K_l),
                            ("view.sizes", lambda: v.real_size, pygame.K_r),
                            ("view.explain", lambda: s.explain.enabled, pygame.K_y)):
            a0 = get(); H.click_control(app, cid); a1 = get(); H.key(app, k); a2 = get()
            toggles[cid] = [a1 != a0, a2 == a0]          # flipped by the button, back by the key
            assert a1 == (not a0) and a2 == a0, (cid, a0, a1, a2)
        o["toggles"] = toggles
        z = [cam.zoom]
        H.click_control(app, "view.zoom", payload=1); z.append(cam.zoom)
        H.key(app, pygame.K_MINUS); z.append(cam.zoom)
        H.key(app, pygame.K_EQUALS); z.append(cam.zoom)
        H.click_control(app, "view.home"); z.append(cam.zoom)
        o["zoom"] = z
        assert z[1] > z[0] and z[2] < z[1] and z[3] > z[2], z
        assert abs(z[4] - z[0]) <= 1e-12 * z[0], "view.home did not restore the home zoom"
        slider = H.find_control(app, "view.zoom_slider")
        H.click(app, (slider.rect.centerx, slider.rect.top + 3))
        o["slider_fraction_high"] = cam.zoom_fraction > 0.9
        assert o["slider_fraction_high"], cam.zoom_fraction
        H.key(app, pygame.K_h)
        assert abs(cam.zoom - z[0]) <= 1e-12 * z[0], "H did not restore the home zoom"
        empty = (app.ctx.width * 0.5, app.ctx.height * 0.45)
        assert not app.ui.blocks((int(empty[0]), int(empty[1]))), empty
        H.mouse_move(app, empty); H.step(app, 1)
        zw = cam.zoom
        H.post(pygame.MOUSEWHEEL, x=0, y=-1, flipped=False); H.step(app, 1)
        o["wheel_zoomed_out"] = cam.zoom < zw
        assert o["wheel_zoomed_out"], (zw, cam.zoom)
        H.key(app, pygame.K_h)
        help_seq = [s.help_visible]
        H.click_control(app, "view.help"); help_seq.append(s.help_visible)
        H.key(app, pygame.K_ESCAPE); help_seq.append(s.help_visible)
        H.key(app, pygame.K_SLASH); help_seq.append(s.help_visible)
        H.click(app, (2, app.ctx.height // 2)); help_seq.append(s.help_visible)
        o["help"] = help_seq
        assert help_seq == [False, True, False, True, False], help_seq
        select_from_list("Earth")                                   # closes the list
        e0 = s.inspector_expanded
        H.click_control(app, "inspector.expand"); e1 = s.inspector_expanded
        H.click_control(app, "inspector.expand"); e2 = s.inspector_expanded
        o["inspector"] = [e0, e1, e2]
        assert e1 != e0 and e2 == e0, o["inspector"]
        H.key(app, pygame.K_b); b1 = s.show_body_list
        H.click_control(app, "panel.bodies.close")
        o["bodies_list"] = [b1, s.show_body_list]
        assert b1 and not s.show_body_list, o["bodies_list"]
        # explain panel: an edit burst, then quiet past SETTLE_MS, then close
        select_from_list("Mars")
        H.key(app, pygame.K_3)
        H.click_control(app, "edit.step", payload=("mass", 3))
        H.step(app, 30)
        o["explain_report"] = s.explain.report is not None
        assert o["explain_report"], "no explain report after an edit"
        maths = H.find_control(app, "explain.maths")
        o["maths_offered"] = maths is not None
        if maths is not None:
            H.click_control(app, "explain.maths"); m1 = s.show_maths
            H.click_control(app, "explain.maths")
            o["maths_toggle"] = [m1, s.show_maths]
            assert m1 and not s.show_maths, o["maths_toggle"]
        H.click_control(app, "explain.close")
        o["explain_closed"] = s.explain.report is None
        assert o["explain_closed"], "explain.close did not dismiss the report"
        H.key(app, pygame.K_1)
        # display: window size, fullscreen, grid -- each put back as it was found
        ctx = app.ctx
        o["display_enabled"] = {cid: (lambda c: None if c is None else bool(c.enabled))(
            H.find_control(app, cid)) for cid in ("view.grid", "view.window", "view.fullscreen")}
        size0, label0 = (ctx.width, ctx.height), ctx.window_size_label
        labels = [label0]
        H.click_control(app, "view.window", frames=2); labels.append(ctx.window_size_label)
        changed = (ctx.width, ctx.height) != size0
        for _ in range(8):
            if ctx.window_size_label == label0:
                break
            H.key(app, pygame.K_w, frames=2); labels.append(ctx.window_size_label)
        o["window_labels"] = labels
        o["window_changed_then_restored"] = [changed, (ctx.width, ctx.height) == size0]
        assert changed and (ctx.width, ctx.height) == size0, (labels, size0, ctx.width, ctx.height)
        f0 = ctx.fullscreen
        H.click_control(app, "view.fullscreen", frames=2); f1 = ctx.fullscreen
        H.key(app, pygame.K_f, mod=pygame.KMOD_CTRL, frames=2); f2 = ctx.fullscreen
        o["fullscreen"] = [f0, f1, f2, (ctx.width, ctx.height) == size0]
        assert f1 != f0 and f2 == f0 and (ctx.width, ctx.height) == size0, o["fullscreen"]
        if o["display_enabled"]["view.grid"]:
            g0 = ctx.s
            H.click_control(app, "view.grid", frames=2)
            H.key(app, pygame.K_g, frames=2)
            assert ctx.s == g0 and (ctx.width, ctx.height) == size0
        o["after"] = snap()

    @flow("quit")
    def _(o):
        H.click_control(app, "app.quit")
        o["armed_after_first"] = st().quit_armed
        H.key(app, pygame.K_ESCAPE)
        o["armed_after_esc"] = st().quit_armed
        H.click_control(app, "app.quit")
        H.click_control(app, "app.quit", frames=0)
        rc = app.run()                     # the one frame processes the second press, then exits
        o["run_returned"] = rc
        o["running"] = st().running
        assert o["armed_after_first"] and not o["armed_after_esc"] and rc == 0 and not st().running

    kernels = H.kernel_status()
    ok = all(f["ok"] for f in flows.values()) and H.kernels_still_ok()
    H.write_json(a.out, {"repo": a.repo, "ok": ok, "kernels": kernels, "flows": flows})
    for name, f in flows.items():
        print("%-22s %s" % (name, "ok" if f["ok"] else "FAIL\n" + f["error"]))
    print("functional[%s]: %d/%d flows ok; kernels at end %s" % (
        kernels["requested"], sum(f["ok"] for f in flows.values()), len(flows), kernels))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
