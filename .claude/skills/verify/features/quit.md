# Quit

## Sub-features

- Power button `app.quit` (`_build_view_buttons`, `src/app/ui.py`): first press arms
  (`AppState.request_quit` sets `quit_armed`, label "Really quit?"), second press sets
  `running = False`.
- Esc while armed disarms (`AppState.cancel_quit`, global keys in `src/app/input.py`).
- Cmd/Ctrl+W arms like the button; Cmd/Ctrl+Q and the window's close (`pygame.QUIT`) quit at
  once; start menu Quit / Q (`AppState.quit_now`) quits without arming.
- `App.run` (`src/app/main.py`) loops `step_once` while running, then `ctx.close()`,
  `pygame.quit()`, returns 0. `fastkernels._at_exit` keeps exit from hanging or crashing
  when the kernel loader is mid-compile (bounded by `SHUTDOWN_JOIN_S`).

## How to get to it (user POV)

Click the power icon at the top right: it turns into "Really quit?"; click again to leave,
or press Esc to change your mind. Cmd+Q or closing the window quits immediately.

## Driving it with the verify harness

- `quit`: `app.quit` -> armed; Esc -> disarmed; `app.quit` twice (the second press is posted
  and handled by the one frame `App.run()` steps) -> `run()` returns 0, `running` False.
- smoke.py ends every run by posting `pygame.QUIT` and requiring `App.run()` to return 0.
- verify.sh's `STEP_TIMEOUT` (600 s) turns a process that never exits into a FAIL.

## Gotchas

- The scripts load the kernels synchronously, so the exit-while-compiling path
  (`fastkernels._at_exit`, `os._exit`) is not exercised here; `tests/test_fastkernels.py`
  owns it (run by `verify.sh --full`).
- Cmd+Q, Cmd+W and start-menu Quit are not driven by any flow.
- After `app.run()` pygame is shut down: build a new App (`H.make_app`) before driving again.
