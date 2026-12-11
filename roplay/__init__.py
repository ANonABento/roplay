"""RoPlay robotics stack."""

import os as _os

# OpenBLAS (numpy / scipy on the Thor; the Mac's Accelerate ignores this) starts one thread per core of the
# machine (14), but our processes are pinned to 3 cores the robot's own services keep busy (load ~24): the
# threads fight over them. Measured 12-11, one rehearsal (scene 20261211_110720, the cube): 274 s with the
# default, 22 s with one thread (the Mac: 24 s). Our matrices are small (IK, fits), so one thread loses
# nothing. Set before numpy loads (`python -m roplay...` imports this first); an explicit value wins.
_os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
