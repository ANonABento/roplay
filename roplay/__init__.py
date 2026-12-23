"""RoPlay robotics stack."""

import os as _os

# OpenBLAS (numpy / scipy on the Thor; the Mac's Accelerate ignores this) starts one thread per core of the
# machine (14), but our processes are pinned to 3 cores the robot's own services keep busy. Measured 12-11 with
# warm caches, one rehearsal (the cube): 15.6 s with 14 threads, 14.8 s with one -- a ~5 % gain. (A 274 s rehearsal
# first blamed on this was a reach-map rebuild: roplay/motion/reach.py _fingerprint.) Set before numpy loads
# (`python -m roplay...` imports this first); an explicit value wins.
_os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
