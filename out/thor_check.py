"""Scratch: can this venv's NVRTC (cuda.core) and Warp compile for Thor's sm_110 (compile only)?"""
import cuda.core
from cuda.core import Program, ProgramOptions

src = 'extern "C" __global__ void k(float* a){a[threadIdx.x]*=2.f;}'
for arch in ("sm_120", "sm_110", "sm_87"):
    try:
        o = Program(src, "c++", ProgramOptions(arch=arch)).compile("cubin")
        print(arch, "NVRTC cubin ok", len(o.code))
    except Exception as e:  # noqa: BLE001
        print(arch, "NVRTC FAIL", type(e).__name__, str(e)[:160])

import warp as wp  # noqa: E402

wp.init()


@wp.kernel
def kk(a: wp.array(dtype=float)):
    a[wp.tid()] = a[wp.tid()] * 2.0


for arch in (120, 110):
    try:
        m = wp.get_module(kk.__module__)
        out = m.compile(device=None, output_dir="out/_warp_sm", output_name=None, output_arch=arch) if hasattr(m, "compile") else None
        print("warp", arch, "compile ok", out)
    except Exception as e:  # noqa: BLE001
        print("warp", arch, "FAIL", type(e).__name__, str(e)[:200])
print("cuda.core", cuda.core.__version__, "warp", wp.__version__, "warp toolkit", wp.context.runtime.toolkit_version)
