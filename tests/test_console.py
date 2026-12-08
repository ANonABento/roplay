"""Operator console: the voice-log parser (pure)."""

import pytest

from roplay.runtime.g2.console import voicelog

T = "2026-11-30 06:58:"


def ev(line):
    return voicelog.parse(line)["ev"]


def test_turn_events():
    assert ev(T + "02,530 [board] [voice] speech  turn 29 started") == {"k": "speech", "turn": 29}
    assert ev(T + "03,358 [voice] partial \"I didn't say\"") == {"k": "partial", "text": "I didn't say"}
    assert ev(T + "02,000 [board] [voice] endturn p=0.99 after 224 ms silence (204 ms) -> end") == {"k": "endturn"}
    assert ev(T + "01,998 [voice] endturn p=0.99 (201 ms)") is None  # the Thor's echo of the same end
    h = ev(T + "02,190 [voice] stt        184 ms backend='nemotron' audio_s=0.64 wall_s=0.62 lag_s=0.415 "
                "first_words_s=None text=\"No, it's not the Coke.\"")
    assert h == {"k": "heard", "text": "No, it's not the Coke.", "ms": 184.0, "backend": "nemotron", "lag_s": 0.415}
    r = ev(T + "04,532 [voice] respond   2339 ms reply='Hey there! What can I get for you today?'")
    assert r == {"k": "reply", "text": "Hey there! What can I get for you today?", "ms": 2339.0}
    assert ev(T + "02,521 [voice] turn    end-of-speech -> first reply audio 0.75 s") == {"k": "speaking", "first_s": 0.75}
    assert ev(T + "05,376 [voice] turn    end-of-speech -> reply finished 3.60 s") == {"k": "done", "s": 3.6}


def test_barge_recheck_skip_and_status():
    c = ev(T + "56,662 [voice] barge   cut after 0.7 s of speech; customer heard 'Sure-' (of 'Sure thing, what?')")
    assert c == {"k": "cut", "after_s": 0.7, "heard": "Sure-", "of": "Sure thing, what?"}
    assert ev(T + "06,826 [voice] barge   hold after 0.84 s")["k"] == "barge"
    r = ev(T + "27,013 [voice] recheck 'I want to' -> 'I want to Coke.' (cut off after 'to', 497 ms)")
    assert r["from"] == "I want to" and r["to"] == "I want to Coke." and not r["kept"]
    assert ev(T + "28,003 [voice] recheck '' -> 'Thank you.' ignored, kept the streamed text (nothing heard)")["kept"]
    assert ev(T + "47,607 [voice] skip    'Yes.': backchannel / our own echo while we talked")["k"] == "skip"
    assert ev(T + "44,958 [voice] brain   role=fast_food_counter persona=rookie") == {
        "k": "persona", "persona": "rookie", "role": "fast_food_counter", "scenario": None, "brain": "llm"}
    t = ev(T + "44,958 [voice] brain   tools role=tidy_up persona=burnout scenario=tidy_live decider=http://x")
    assert t["k"] == "persona" and t["scenario"] == "tidy_live" and t["brain"] == "tools"
    # the tool brain's other lines are not a persona change (they used to blank the persona)
    c = ev(T + "45,000 [voice] brain   heard 'A burger, please.' -> calls ['order(items=burger)', 'fetch(item=burger)'] "
               "(prefetch hit, started 212 ms early)")
    assert c == {"k": "calls", "heard": "A burger, please.", "calls": ["order(items=burger)", "fetch(item=burger)"],
                 "early_ms": 212}
    assert ev(T + "45,000 [voice] brain   heard 'Hi.' -> calls []")["calls"] == []
    assert ev(T + "45,000 [voice] brain   prefetch on 'a burger'") == {"k": "prefetch", "text": "a burger"}
    assert ev(T + "45,000 [voice] brain   waiting for the last turn's tool to finish")["k"] == "brain"
    assert ev(T + "46,151 [voice] vocab   {'core': ['core']} (39 words)") == {"k": "vocab", "n": 39}
    assert ev(T + "14,597 [board] [voice] front   cpu 44.7% of one core, link up") == {"k": "front", "cpu": 44.7, "link": "up"}
    assert ev(T + "14,597 [voice] front   voice board disconnected: OSError()")["link"] == "down"
    m = ev(T + "08,177 [board] [voice] mic     {'windows': 1} mic_rms_max=0.0036 ref_rms_max=0.0000 speech_p_max=0.91")
    assert m == {"k": "mic", "rms": 0.0036, "p": 0.91}


def test_levels_and_odd_lines():
    p = voicelog.parse(T + "02,190 [voice] front   voice board disconnected: ConnectionResetError()")
    assert p["src"] == "voice" and p["lvl"] == "warn" and p["ts"] == "06:58:02.190" and p["at"] > 0
    assert voicelog.parse("Traceback (most recent call last):")["lvl"] == "error"
    assert voicelog.parse(T + "00,000 OneLogger: Setting error_handling_strategy to X")["lvl"] == "info"
    # the customer's words never make a line an error
    assert voicelog.parse(T + "00,000 [voice] stt   9 ms backend='n' text='that failed, error!'")["lvl"] == "info"
    assert voicelog.parse("   \n") is None


def test_tool_lines_show_the_arm_at_work():
    """12-04: an 80 s twin fetch showed as LLM time in one merged bubble, and the robot read 'idle'."""
    s = ev(T + "46,000 [voice] tool    fetch(item=sock roll) started; said 'Understood! I will put it in the bin!'")
    assert s == {"k": "tool", "what": "fetch(item=sock roll)", "state": "start",
                 "said": "Understood! I will put it in the bin!"}
    assert ev(T + "46,000 [voice] tool    order(items=can) started")["said"] == ""
    p = ev(T + "55,000 [voice] tool    fetch(item=can) still running (9 s): saying 'Still on it.'")
    assert p == {"k": "tool", "what": "fetch(item=can)", "state": "progress", "s": 9.0, "line": "Still on it."}
    e = voicelog.parse(T + "59,000 [voice] tool    fetch(item=can) failed in 74.2 s")
    assert e["ev"] == {"k": "tool", "what": "fetch(item=can)", "state": "end", "status": "failed", "s": 74.2}
    assert e["lvl"] == "warn"  # a missed pick is the job's news, not a software error
    assert voicelog.parse(T + "59,000 [voice] tool    order(items=can) done in 0.0 s")["lvl"] == "info"


def test_live_mic_level_and_first_token_audio_times():
    """The mic meter's few-a-second level (segment.py LEVEL_HZ) and the per-turn llm1st / tts1st times."""
    p = voicelog.parse(T + "08,177 [board] [voice] level   mic_rms=0.0123 speech_p=0.87")
    assert p["ev"] == {"k": "level", "rms": 0.0123, "p": 0.87} and p["src"] == "board" and p["lvl"] == "info"
    assert ev(T + "04,100 [voice] llm1st     312 ms piece='Sure'") == {"k": "llm1st", "ms": 312.0}
    assert ev(T + "04,300 [voice] tts1st     205 ms seconds=0.84") == {"k": "tts1st", "ms": 205.0, "audio_s": 0.84}


def test_segmenter_logs_a_live_level(monkeypatch, caplog):
    import logging

    import numpy as np

    from roplay.runtime.g2.voice import segment

    monkeypatch.setattr(segment, "LEVEL_HZ", 4.0)
    seg = segment.Segmenter.__new__(segment.Segmenter)  # just the level bookkeeping: no VAD models
    seg._lvl_last, seg._lvl_peak, seg._lvl_p = 0.0, 0.0, 0.3
    seg._mic_peak, seg._ref_peak, seg._p_max, seg._last_log = 0.0, 0.0, 0.0, 0.0
    lines = []
    with caplog.at_level(logging.INFO, logger="roplay.voice"):
        seg._level(np.full(1600, 0.01, np.float32), 1.0)
        seg._level(np.full(1600, 0.01, np.float32), 1.1)  # within 1 / 4 Hz: nothing
        seg._level(np.full(1600, 0.02, np.float32), 1.3)
        lines = [r.getMessage() for r in caplog.records if "[voice] level" in r.getMessage()]
    assert len(lines) == 2 and voicelog.event("board", lines[0]) == {"k": "level", "rms": 0.01, "p": 0.3}
    assert voicelog.event("board", lines[1])["rms"] == 0.02


def test_failed_and_stopped_tools_end_with_their_own_words():
    """brain_link logs "<what> <status> in X s: <say>" after a failure / stop: the line must still end the tool (the
    console's arm item and Robot meter kept counting otherwise), and carry the tool's words."""
    e = voicelog.parse(T + "59,000 [voice] tool    fetch(item=can) failed in 74.2 s: Missed can at lift: it slipped out. "
                           "Gripper open, arm above the table.")
    assert e["ev"] == {"k": "tool", "what": "fetch(item=can)", "state": "end", "status": "failed", "s": 74.2,
                       "say": "Missed can at lift: it slipped out. Gripper open, arm above the table."}
    assert e["lvl"] == "warn"
    s = voicelog.parse(T + "59,000 [voice] tool    pick(item=burger_box_0) stopped in 3.1 s: Stopped at lift: holding "
                           "burger_box_0, holding still. (console PAUSE)")
    assert s["ev"]["state"] == "end" and s["ev"]["status"] == "stopped" and s["ev"]["s"] == 3.1
    assert s["ev"]["say"].startswith("Stopped at lift") and s["lvl"] == "warn"
    # the words may hold anything, " in 2 s" too: the first " <status> in X s" ends the call text
    w = ev(T + "59,000 [voice] tool    fetch(item=can) error in 0.4 s: RuntimeError: timed out in 2.0 s")
    assert w["what"] == "fetch(item=can)" and w["status"] == "error" and w["s"] == 0.4
    assert w["say"] == "RuntimeError: timed out in 2.0 s"
    # a call the staff's pause refused never started: its own state, a warning, not an error
    r = voicelog.parse(T + "59,000 [voice] tool    fetch(item=can) refused: system PAUSE (console)")
    assert r["ev"] == {"k": "tool", "what": "fetch(item=can)", "state": "refused", "say": "system PAUSE (console)"}
    assert r["lvl"] == "warn"
    # a done tool keeps its old shape (no words)
    assert "say" not in ev(T + "59,000 [voice] tool    order(items=can) done in 0.0 s")


def test_start_up_steps_and_the_mute():
    """run.py's start-up steps (the console's Starting list) and the voice's MUTED / GO (its Ready)."""
    p = voicelog.parse(T + "10,000 [voice] step    arm ok: real arm up (GDK connected)")
    assert p["ev"] == {"k": "step", "id": "arm", "ok": True, "detail": "real arm up (GDK connected)"} and p["lvl"] == "info"
    p = voicelog.parse(T + "10,000 [voice] step    arm fail: RuntimeError: GDK is not initialized")
    assert p["ev"] == {"k": "step", "id": "arm", "ok": False, "detail": "RuntimeError: GDK is not initialized"}
    assert p["lvl"] == "error"
    assert ev(T + "11,000 [voice] step    models ok: stt nemotron + whisper, tts qwen3fast, brain tools")["id"] == "models"
    assert ev(T + "12,000 [voice] system  MUTED (waiting for Go on the console): listening, not answering") == \
        {"k": "system", "mode": "muted", "why": "waiting for Go on the console"}
    assert ev(T + "13,000 [voice] system  GO (gate open) after 12.0 s muted")["mode"] == "run"
