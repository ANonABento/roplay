"""rally_play.smooth_stop brakes from what the arm was last sent (12-13 twin R1 arm: at NEAR the link-speed clip held
the command back, the desired path ran on ahead, and the stop chased it for ~100 ms past the stop word)."""

from types import SimpleNamespace

from roplay.rally.rally_play import smooth_stop

J = ["j1", "j2"]
RATE = 100.0


class _Clock:
    def __init__(self):
        self.t = 0.0

    def now(self):
        return self.t


class _Drive:
    """The parts of rally_play.Drive smooth_stop reads; go() records each command (no clip)."""

    def __init__(self, des, prev, last_cmd, prev_cmd, clock, ff=None):
        self.des, self.prev, self.last_cmd, self.prev_cmd, self.ff = des, prev, last_cmd, prev_cmd, ff
        self.clock, self.sent = clock, []

    def vel(self):
        return {j: (self.des[j] - self.prev[j]) * RATE for j in J}

    def go(self, q, qd=None, qdd=None):
        self.prev, self.des = self.des, dict(q)
        self.sent.append(dict(q))
        self.clock.t += 1.0 / RATE


def _rally(clock, decel=5.0):
    return SimpleNamespace(names=J, rate=RATE, robot=SimpleNamespace(now=clock.now, speed_cap=SimpleNamespace(decel=decel)))


def test_the_stop_starts_from_the_last_command_not_the_path_ahead_of_it():
    clock = _Clock()
    # the path is 30 mrad ahead of the command and moving at 0.26 rad/s; the command moves at 0.185 rad/s
    d = _Drive(des={"j1": 0.130, "j2": -0.130}, prev={"j1": 0.1274, "j2": -0.1274},
               last_cmd={"j1": 0.100, "j2": -0.100}, prev_cmd={"j1": 0.09815, "j2": -0.09815}, clock=clock)
    smooth_stop(_rally(clock), SimpleNamespace(acc=25.0), d)
    rest = d.sent[-1]
    # 0.185 rad/s braked at 5 rad/s2: ~3.4 mrad past the last command; never out to where the path had got to
    assert abs(rest["j1"] - 0.100) < 0.006 and abs(rest["j2"] + 0.100) < 0.006
    assert all(abs(a["j1"] - b["j1"]) * RATE <= 0.185 + 1e-6 for a, b in zip(d.sent[1:], d.sent))  # never speeds up
    assert len(d.sent) <= 6  # ~40 ms


def test_with_a_feedforward_the_stop_still_brakes_the_path():
    clock = _Clock()
    d = _Drive(des={"j1": 0.130, "j2": -0.130}, prev={"j1": 0.1274, "j2": -0.1274},
               last_cmd={"j1": 0.160, "j2": -0.160}, prev_cmd={"j1": 0.157, "j2": -0.157}, clock=clock, ff=object())
    smooth_stop(_rally(clock), SimpleNamespace(acc=25.0), d)
    assert abs(d.sent[-1]["j1"] - 0.130) < 0.01  # from `des` (the shifted command leads it by design)
