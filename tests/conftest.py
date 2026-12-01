"""Test-wide environment: no window and no audio device.

Every render/app test module already sets SDL_VIDEODRIVER=dummy at its top.
The audio driver is set here for the fifteen modules that call
``pygame.init()``, which initialises the mixer: on a machine whose audio
device is in a bad state CoreAudio takes fifteen seconds to fail, and the
sandbox never plays a sound.
"""

import os

os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

# Load the compiled physics kernels before any test runs, so no test depends
# on when the app's background warm-up would have finished: every test runs
# the compiled path, or -- with STARSANDBOX_NO_NUMBA=1, or without numba --
# the numpy path, from its first substep to its last.
from src import fastkernels  # noqa: E402

fastkernels.warm_up()
