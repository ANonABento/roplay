"""The head stereo source's pairing (stereo_robot.GdkStereoSource) against a fake GDK on a simulated clock (pp7, 12-16
robot: with the GPU tracker the budget stage's pairs/s fell from 25-26 to 20-24 and `unpaired` went from 139 to 357
per 30 s, though each pair was 3x faster).

The camera: hardware-synced pairs (left and right carry the same stamp) at 30 Hz, but the two images arrive
separately -- the right a few ms after the left on some frames, before it on others. get_nearest_image hands back the
nearest right image there is *now* (the case the robot showed; if it waited for the stamp, nothing here would differ).
A slow tracker (the CPU path, ~30 ms a pair) comes back to the camera long after both halves of the next pair have
arrived; a fast one (the GPU path, ~5 ms) polls every POLL_S and catches a left image before its right one is in."""

from types import SimpleNamespace

import numpy as np

from roplay.rally import stereo_robot
from roplay.rally.stereo_robot import GdkStereoSource

PERIOD = 1 / 30


class Clock:
    t = 0.0


class FakeCam:
    """Frame k is captured at k * PERIOD; its left image arrives `lat` later, its right `lat + skew[k]` later."""

    def __init__(self, clock: Clock, skew_s: np.ndarray, lat_s: float = 0.012):
        self.clock, self.skew, self.lat = clock, skew_s, lat_s

    def _arrived(self, side):
        t = self.clock.t
        k = int(np.floor((t - self.lat) / PERIOD))
        out = []
        for j in range(max(0, k - 3), k + 2):
            at = j * PERIOD + self.lat + (self.skew[j] if side == "R" else 0.0)
            if at <= t:
                out.append(j)
        return out

    def _img(self, j):
        ns = int(round(j * PERIOD * 1e9))
        return SimpleNamespace(timestamp_ns=ns, data=b"", width=1920, height=1536)

    def get_latest_image(self, kind, timeout):
        got = self._arrived("L")
        if not got:
            raise RuntimeError("nothing yet")
        return self._img(max(got))

    def get_nearest_image(self, kind, ns, wait_ms):
        got = self._arrived("R")
        if not got:
            return None
        return self._img(min(got, key=lambda j: abs(j * PERIOD * 1e9 - ns)))


class FakeTracker:
    def __init__(self, clock: Clock, proc_s: float, seed: int = 1):
        self.clock, self.proc, self.n = clock, proc_s, 0
        self.rng = np.random.default_rng(seed)

    def submit(self, stamp, left, right):
        self.clock.t += self.proc * self.rng.uniform(0.7, 1.3)  # +-30 %: processing time (cv2 / the GPU release the GIL: only the clock matters)
        self.n += 1


def run(proc_s: float, secs: float = 30.0, seed: int = 0):
    """The source's own loop (step, else sleep POLL_S) on the simulated clock: (pairs/s, unpaired per 30 s)."""
    rng = np.random.default_rng(seed)
    n = int(secs / PERIOD) + 10
    skew = rng.uniform(-0.004, 0.003, n)  # right arrives up to 4 ms before / 3 ms after the left
    clock = Clock()
    tr = FakeTracker(clock, proc_s)
    src = GdkStereoSource(tr, now=lambda: clock.t, gdk=SimpleNamespace(CameraType=SimpleNamespace(
        kHeadStereoLeft="L", kHeadStereoRight="R")), cam=FakeCam(clock, skew))
    src.to_robot = lambda ns: ns * 1e-9
    while clock.t < secs:
        if not src.step():
            clock.t += stereo_robot.POLL_S
    return src.pairs / secs, src.unpaired * 30.0 / secs


def test_a_fast_tracker_does_not_lose_pairs_to_a_right_image_still_on_its_way():
    slow = run(0.030)
    fast = run(0.005)
    # every synced pair is used when the tracker is fast (30 Hz camera), and a fast tracker never pairs worse than a
    # slow one
    assert fast[0] >= 29.0, fast
    assert fast[1] <= 1.0, fast
    assert fast[0] >= slow[0] - 0.5, (slow, fast)


def test_a_really_unsynced_pair_is_still_dropped_at_once():
    clock = Clock()
    clock.t = 1.0
    tr = FakeTracker(clock, 0.005)
    left = SimpleNamespace(timestamp_ns=1_000_000_000, data=b"", width=1, height=1)
    right = SimpleNamespace(timestamp_ns=1_009_000_000, data=b"", width=1, height=1)  # 9 ms newer: not this pair's
    cam = SimpleNamespace(get_latest_image=lambda k, t: left, get_nearest_image=lambda k, ns, w: right)
    src = GdkStereoSource(tr, now=lambda: clock.t, gdk=SimpleNamespace(CameraType=SimpleNamespace(
        kHeadStereoLeft="L", kHeadStereoRight="R")), cam=cam)
    assert not src.step() and src.unpaired == 1 and not src.step() and src.unpaired == 1
