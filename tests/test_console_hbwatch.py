"""The dead-man's health (console r3 item 1): hbwatch.py's gaps per source and as the gate counts them, and the console
server putting them on the lease message (helper counted / not, a page's reconnect kept apart)."""
from roplay.runtime.g2 import motion_gate
from roplay.runtime.g2.console import hbwatch as H


def beats(w, src, t0, n, every=0.1, counted=True):
    for i in range(n):
        w.beat(src, counted, t0 + i * every)
    return t0 + (n - 1) * every


def test_rule_is_the_gates():
    assert H.DEADMAN_S == motion_gate.HB_TIMEOUT_S
    assert H.WARN_S == motion_gate.HB_TIMEOUT_S / 2
    s = H.HbWatch().summary(0.0)
    assert s["rule"] == {"every_ms": 100, "deadman_ms": 500, "warn_ms": 250, "window_s": 60}


def test_last_and_worst_gap_and_window():
    w = H.HbWatch()
    t = beats(w, "p1", 100.0, 10)
    w.beat("p1", True, t + 0.7)  # one 700 ms hiccup
    t = beats(w, "p1", t + 0.8, 10)
    s = w.summary(t)
    assert s["gate"]["last_ms"] == 100 and s["gate"]["worst_ms"] == 700
    assert s["sources"]["p1"]["worst_ms"] == 700
    # a minute later the hiccup has left the window
    t = beats(w, "p1", t + 0.1, 620)
    assert w.summary(t)["gate"]["worst_ms"] == 100


def test_open_gap_counts():
    w = H.HbWatch()
    t = beats(w, "p1", 0.0, 5)
    assert w.summary(t + 0.9)["gate"]["worst_ms"] == 900  # nothing since: already a 900 ms gap


def test_helper_covers_a_quiet_page_and_uncounted_beats_dont():
    w = H.HbWatch()
    t = beats(w, "p1", 0.0, 3)
    for i in range(1, 15):  # the page freezes 1.4 s; the helper's beats (counted) keep the gate fed
        w.beat(H.HELPER, True, t + i * 0.1)
    w.beat("p1", True, t + 1.45)
    s = w.summary(t + 1.5)
    assert s["sources"]["p1"]["worst_ms"] == 1450
    assert s["gate"]["worst_ms"] <= 100
    w2 = H.HbWatch()
    t = beats(w2, "p1", 0.0, 3)
    for i in range(1, 15):
        w2.beat(H.HELPER, False, t + i * 0.1)  # not counted: the gate saw nothing
    w2.beat("p1", True, t + 1.45)
    assert w2.summary(t + 1.5)["gate"]["worst_ms"] == 1450


def test_reconnect_gap_counts_and_the_close_is_kept():
    w = H.HbWatch()
    t = beats(w, "p1", 0.0, 5)
    w.forget("p1", t + 1.0)  # a frozen tab: its socket closes as it resumes
    t = beats(w, "p2", t + 1.2, 5)  # ... and it reconnects as p2: a 1.2 s gap
    s = w.summary(t)
    assert s["gate"]["worst_ms"] == 1200  # it would have stopped a run: never hidden
    assert s["gate"]["worst_ago_ms"] == 400
    assert s["closes_ago_ms"] == [600]
    assert "p1" not in s["sources"]


def test_loop_lag():
    w = H.HbWatch()
    w.lag(0.002, 1.0)
    w.lag(0.31, 1.5)
    w.lag(-0.001, 2.0)
    s = w.summary(2.0)
    assert s["loop"]["worst_ms"] == 310 and s["loop"]["last_ms"] == 0 and s["loop"]["worst_ago_ms"] == 500
