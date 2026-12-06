"""The cuRobo tests as on a machine without cuRobo / torch / CUDA: those imports fail (sys.modules[...] = None)."""
import sys

for m in ("curobo", "torch", "warp"):
    sys.modules[m] = None
import pytest  # noqa: E402

sys.exit(pytest.main(["-q", "-p", "no:cacheprovider", "-rs", "tests/test_curobo_legs.py", "tests/test_curobo_service.py"]))
