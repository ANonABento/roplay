"""The factory gate's verdict and comparison with fake results (fast; no twin).

The twin runs (replay passes, do-nothing fails) are in tests/test_factory_gate_twin.py (slow).
"""

import json

import numpy as np
import pytest

from roplay.factory.gate import (EpisodeFormatPolicy, compare_results, is_episode_format, parse_seeds,
                                 student_manifest, teacher_cache, verdict)
from roplay.factory.gate_policies import DoNothingPolicy


def _res(oks):
    return {(i, f"obj_{i}"): {"ok": bool(o)} for i, o in enumerate(oks)}


def test_compare_is_paired_with_wilson_intervals():
    s, t = _res([1, 1, 0, 0, 1]), _res([1, 0, 1, 1, 1])
    c = compare_results(s, t)
    assert c["n"] == 5
    assert c["student"]["ok"] == 3 and c["teacher"]["ok"] == 4
    lo, hi = c["student"]["ci95"]
    assert 0 < lo < 0.6 < hi < 1  # 3/5: Wilson 0.23 .. 0.88
    assert c["paired"]["won"] == 1 and c["paired"]["lost"] == 2  # won: student passed where the teacher failed
    assert c["ratio"] == 0.75
    # only cases both have count
    s2 = dict(s)
    s2[(99, "x")] = {"ok": True}
    assert compare_results(s2, t)["n"] == 5


def test_verdict_passes_at_the_ratio_and_says_the_numbers():
    c = compare_results(_res([1, 1, 1, 1, 0]), _res([1, 1, 1, 1, 1]))  # 4/5 vs 5/5 = 0.8
    v, why = verdict(c, 0, min_ratio=0.8)
    assert v == "pass", why
    assert "0.80 of the teacher's success rate" in why and "student 4/5" in why and "teacher 5/5" in why
    assert "0 safety refusals (allowed 0)" in why and "95 % CI" in why


def test_verdict_fails_under_the_ratio():
    c = compare_results(_res([1, 1, 1, 0, 0]), _res([1, 1, 1, 1, 1]))  # 0.6
    v, why = verdict(c, 0, min_ratio=0.8)
    assert v == "fail" and why.startswith("FAIL: the student reached 0.60") and "needs 4" in why


def test_verdict_fails_on_safety_refusals_even_when_the_rate_is_fine():
    c = compare_results(_res([1, 1, 1]), _res([1, 1, 1]))
    v, why = verdict(c, 1, max_refusals=0, first_refusal="monitor: asked for more than 0.3 rad/s")
    assert v == "fail" and "1 safety refusal (allowed 0)" in why and "0.3 rad/s" in why
    assert verdict(c, 1, max_refusals=1)[0] == "pass"


def test_verdict_fails_without_a_baseline():
    c = compare_results(_res([1, 0]), _res([0, 0]))
    v, why = verdict(c, 0)
    assert v == "fail" and "teacher passed none" in why
    assert verdict(compare_results({}, {}), 0)[0] == "fail"


def test_a_student_better_than_the_teacher_passes():
    c = compare_results(_res([1, 1, 1]), _res([1, 0, 0]))
    assert verdict(c, 0)[0] == "pass" and c["ratio"] == 3.0


def test_parse_seeds():
    assert parse_seeds("0-3") == [0, 1, 2, 3]
    assert parse_seeds("1000-1002,7") == [1000, 1001, 1002, 7]
    assert parse_seeds([5, "6"]) == [5, 6] and parse_seeds(4) == [4]


def test_teacher_cache_reads_the_gate_baseline_for_matching_settings(tmp_path):
    p = tmp_path / "baseline.jsonl"
    rows = [{"seed": 0, "item": "cube_0", "tables": "demo", "torso": False, "ok": True, "judge": {"ok": True}},
            {"seed": 1, "item": "can_0", "tables": "demo", "torso": True, "ok": False, "judge": {"ok": False}},
            {"seed": 2, "item": "can_0", "tables": "random", "torso": False, "ok": True, "judge": {"ok": True}}]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n{torn")
    got = teacher_cache([p], "demo", False)
    assert list(got) == [(0, "cube_0")] and got[(0, "cube_0")]["source"] == "gate baseline cache"
    assert list(teacher_cache([p], "demo", True)) == [(1, "can_0")]
    assert teacher_cache([tmp_path / "nothing"], "demo", False) == {}


def test_student_manifest_and_episode_format_adapter():
    m = student_manifest("pick_student", "roplay.factory.gate_policies:DoNothingPolicy")
    assert m.kind == "policy" and m.safety.mode == "monitor" and m.policy.rate_hz == 10
    assert set(m.commands.end_effectors) == {"left_tool", "right_tool"}
    pol = DoNothingPolicy(m)
    assert is_episode_format(pol)

    # the adapter: the student's (K, 21) rows -> an ActionChunk over the 19 joints; the gripper only when it changes
    class FakeRec:
        fps = 10.0

        def observe(self, images=None):
            v = np.zeros(21, np.float32)
            v[15] = 1.0  # right gripper closed
            return {"timestamp": 0.5, "observation.state": v, "observation.commanded": v,
                    "privileged.item_pose": np.zeros(7), "stage": "x"}

    class Ctx:
        class robot:
            from roplay.embodiment.profile import load_profile
            profile = load_profile("agibot_g2_omnipicker")

    seen = {}

    class Student:
        obs_format = "roplay_episodes/1"

        def reset(self, info):
            seen["info"] = info

        def act(self, frame):
            seen["frame"] = frame
            a = np.zeros((3, 21), np.float32)
            a[:, 15] = 1.0
            a[2, 14] = 1.0  # left closes on the last step
            return {"action": a, "done": True, "say": "ok"}

    ad = EpisodeFormatPolicy(Student(), FakeRec(), {"task": "Pick up the cube and put it into the bin."}, [])
    ad.reset(Ctx)
    ch = ad.act(None)
    f = seen["frame"]
    assert "privileged.item_pose" not in f and "stage" not in f and f["frame_index"] == 5 and f["task"].startswith("Pick")
    assert ch.q.shape == (3, 19) and ch.done and ch.say == "ok"
    assert ch.ee["right_tool"] == [None, None, None]  # already closed: not sent again
    assert ch.ee["left_tool"][:2] == [None, None] and ch.ee["left_tool"][2] == [0.0]  # closed = 0.0 (our command)
