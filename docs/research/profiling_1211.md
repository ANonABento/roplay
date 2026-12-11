# Profiling + bug-hunting pass, 12-11 (offline, Mac only)

Scope: the eyes on saved real looks (incl. today's Thor looks), the console server's event loop, the voice
session's waits. Rehearsal internals (sim/rehearse*, motion/*) were left to the rehearsal-speed agent;
table_live.py was read only (another agent edits it). Mac numbers are measured with the eyes venv on the saved
Thor look `out/eyes_newtable/20261211_075502` (look ahead + two side shots); Thor numbers come from the looks'
own `result.json` stages, or are estimated at about 2.5-3x the Mac's.

## Why scene and fit double with side views

On the Thor, the stage groups are scene = scene_* + side_looks, and fit = objects_* + tabletop_*.

- **scene, +3 s:** each side shot was a full `build_scene`, and both ran only after the sweep process exited,
  that is, after the head was back.
  - Measured: side_looks 2.95 s on the Thor; 0.4-0.5 s per shot on the Mac.
  - A side look only needs its cloud, its floor plane, pixels and camera. Regions, the work surface, the voxel map
    and health are about a third of each side scene, and are computed and then unused.
- **fit, +1.4 s:** `to_tabletop` cuts the robot out of each side look's points. The robot-points / KD-tree cache
  kept one joint set, so each side look rebuilt 1.6 M surface points and a tree, and evicted the look-ahead's.
  - `_seen_boxes` then filters the three robots' points concatenated (4.8 M).
  - tabletop_obstacles: 0.03 -> 0.60 s on the Mac; 0.15 -> 1.6 s on the Thor.
- **The head, ~10-11 s:** the sweep at the 0.3 rad/s peak (mean about 0.12-0.15 rad/s) covers 0 -> +0.6 -> -0.6
  -> 0, which is 2.4 rad, plus three 0.5 s settles.
  - Its capture_view process also starts a fresh GDK session (about 2.5 s) before the head starts. This is from
    the 12-10 look's timestamps: the first side shot came 5.4 s after the look-ahead, at the old head speed.

## Table

| # | Issue | Where | Measured cost | Status |
|---|---|---|---|---|
| 1 | `eyes_selfcal.py` verdict crashes (TypeError) when one arm isn't in view (`shift_right` None). Also, an arm whose model is in view but has no depth points on it was reported as a "(0,0,0) shift needed" (the ICP's n=0, no fit). | `scripts/eyes_selfcal.py` verdict; `eyes/selfcal.py` check_look | crash on reach_1122 pregrasp | **fixed** 729a529 |
| 2 | **LOOK NOW asked for a head sweep.** `run_look` passes `ROPLAY_EYES_SWEEP=0` in `env`, but `EyesProcess.look` read the console's own `os.environ` (default on). With the gate open and a fresh heartbeat the head would turn; otherwise capture_view refuses it (wasted work and a warning). | `runtime/g2/eyes_look.py` look | head motion the docs say doesn't happen | **fixed** 63afb8c (it now reads the looker's env; the head moves less, never more) |
| 3 | Side scenes were built only after the sweep process exited, so after the head was back. | `scripts/eyes_scene.py` _look / sweep_finish | Thor: side_looks 2.95 s + fit +1.4 s, run after a ~5 s head return | **fixed** 6e659c6. Each shot's scene and robot tree are built as it lands, during the head wait. The look goes on at the last shot, and `look()` still waits for the head before returning. Mac e2e (sweep stand-in from the saved Thor shots): scene written 0.4 s after the last shot, 2.8 s before the head was back. Expected on the Thor: about 4-5 s off a 24 s sweep look. |
| 4 | Robot points/tree cache held one joint set: each side look rebuilt them and evicted the look-ahead's. | `eyes/obstacles.py` robot_points / robot_tree | tabletop_obstacles with 2 side views 0.60 -> 0.26 s (Mac) | **fixed** 6e659c6 (keeps the last 3, about 60 MB) |
| 5 | LOOK NOW was awaited inside the page's ws read loop, so that page's heartbeats and STOP sat unread for the whole look. | `console/server.py` ws dispatch | 8-40 s (up to the 120 s timeout) of unread heartbeats. The dead-man latches STOP if the gate is open. | **fixed** ab1ea64 (runs as a task, like the other slow commands; test: a pong arrives while the look runs) |
| 6 | `Health.procs` cache never applied: any absent service (edge/llm off is normal) forced a full /proc cmdline scan on every 1 s poll, and inline in `look_busy`. | `console/server.py` Health.procs | about 500 cmdline reads/s on 3 cores (est. 10-30 ms each poll on the Thor) | **fixed** ab1ea64 (absent services are looked for among new pids only; full scan every 10 s or when a known service dies) |
| 7 | `GET /looks` and `GET /looks/{stamp}` parse on the event loop: a pure-Python yaml.safe_load plus every a1/a4 pick log's JSON. That grows with each robot day. | `console/server.py` looks / look | 22 ms Mac for 85 logs (est. 50-70 ms on the Thor now, 0.3-1 s after a few days); per Eyes-view open | **fixed** 4c45d3b (executor) |
| 8 | A warm eyes worker that died once made every later look of the session one-shot, reloading SAM 3. | `eyes_look.py` _look_served | +7.5-8.5 s per look for the rest of the session | **fixed** ba77515 (one restart per session, then one-shot as before) |
| 9 | LOOK NOW is always a one-shot look: SAM 3 load plus robot model every press. Same for the hand-run `eyes_scene.py --local` looks (every look in out/eyes_newtable: `warm: false`). | `console/server.py` run_look; `eyes_look.py __main__` | seg_load 7.5-10.2 s + scene_load 1.6-2.5 s per look (Thor result.json) | **proposed**: `EyesProcess(server=<worker.sock>)` and drop `--out` when it equals the worker's default (the flags must match or the worker answers rc 99). It keeps a worker (GPU memory) alive for 600 s after a LOOK NOW. Needs your OK. |
| 10 | Side scenes do the whole scene layer (regions, work surface, voxel map, health) and then use only the cloud and floor plane. | `scripts/eyes_scene.py` side_scene -> build_scene | about 1/3 of each side scene: Mac 0.15 s, Thor about 0.5 s each | proposed (now mostly hidden in the head wait by #3): a `geometry_only` build_scene |
| 11 | `_seen_boxes` filters the 3 looks' concatenated robot points (4.8 M, nearly the same robot 3 times). | `eyes/obstacles.py` scene_obstacles | about 0.2 s Mac / 0.5 s Thor of the remaining 0.26 s | proposed: crop each look's robot points to the grid box before concatenating, or use only the head bodies' points for side looks |
| 12 | **Sweep head time.** A second capture_view process (new GDK session, about 2.5 s) before the head moves; a 0.5 s settle after the head returns, with no shot after it; the look returns only when the head is back. | `capture_view.py` head_sweep/_head_to; `eyes_scene.py` look() | about 2.5 s + 0.5 s + the remaining head-return time (about 1-3 s after #3) | **proposed, head motion: your call.** (a) Shoot ahead and sweep in one capture process; the look reads the ahead shot as soon as its json lands. (b) No settle after the return move. (c) Return at the last shot, and wait for the head at the next capture or arm move instead. |
| 13 | **Sweep on every look,** including the closer look (`closer_look.py:253`, aim None with `ROPLAY_CLOSER_AIM` off -> `--sweep` again). | `eyes_look.py` capture_flags; `closer_look.py` | about +16 s per look; the closer look sweeps a second time seconds after the first. If it exceeds its 2x p95 budget, the worker is killed. | **proposed, safety: your call.** Reuse the first look's side shots (`--side`) for the closer look and for later items of one order; or sweep only when the rehearsal refuses for unseen space. Dropping the sweep outright would make the closer look's scene fail the unseen-space rule. |
| 14 | `send_all` has no per-client timeout. One frozen /ws page (asleep laptop, dead tunnel) blocks every broadcast once 64 KB is queued, including those from the driving page's own pause/resume/stop handlers. So its heartbeats go unread and the dead-man trips. The same pattern is in feedlink. | `console/server.py:400-408`; `feedlink.py:228-236` | minutes, after about 1-2 min of 10 Hz gate messages to a frozen page | **proposed** (touches connection handling beside the dead-man): `wait_for(send, 0.2 s)` per client and drop a client that times out, or a queue + writer task per client; send the heartbeat p99 warning via create_task |
| 15 | `home("check")` defaults to 300 s, and holds `homing` (blocks START/GO/RESET/LOOK NOW) for 5 min if hung; `live_sh` allows 180 s even for stop/end. | `console/server.py` home, live_sh | up to 300 s | proposed: 30 s as home_line_check |
| 16 | Bench `checks()` reloads the profile yaml on every call; bench run JSON (de)serialised on the loop. | `console/bench.py:133-139,309-314,360` | 8 ms warm / 94 ms first (Mac); est. 25-250 ms on the Thor | proposed: lru_cache on mtime; executor |
| 17 | `llm_job_tick` reads the whole llm_job.log to keep 300 chars. | `console/server.py:521` | MB-sized build logs, once per job tick | proposed: seek to the last 4 KB |
| 18 | The early look is dropped at 6 s (`PRELOOK_MAX_AGE_S`), and with the read-back on it is usually older than that at the claim. If it is still running, the session waits for it and then takes a full new look. | `voice/table_live.py:116,1215` | up to one extra full look (8-24 s) per order | **proposed, freshness rule: your call**: about 30 s (freshlook allows 300 s), or wait-and-recheck instead of a second look |
| 19 | After "yes", the prefetched LLM decision is cancelled and asked again. | `voice/brain.py:347-363` | est. 1-2 s per order | proposed: prefetch with the confirmed state when the partial classifies as yes |
| 20 | The drop check's after-frame `_grab()` has no time bound (3 tries x 60 s). It is serial before "it's in" and before the next item's look. | `voice/table_live.py:877` | about 3 s per item; up to 180 s on a frozen capture | proposed (table_live is another agent's now): bound it as the before-frame; reuse the next item's look frame |
| 21 | Decider timeout 60 s. | `runtime/g2/voice/run.py:584,615` | up to 60 s of silence on a stuck Edge-LLM | proposed: 10-15 s + a spoken retry |
| 22 | `DropCheck(profile)` is built at the first drop. | `voice/table_live.py:888` | 0.5-0.6 s Mac, est. 1.5-2 s Thor, once | proposed: build in `open()` |
| 23 | `readback_seen` waits 3 s for the early look, which takes 8-24 s on the Thor. So "did you mean the cup?" effectively never fires on the robot. | `voice/table_live.py:1170` | correctness | proposed: wait until the yes |
| 24 | An empty item (`fetch(item="")`) runs a full look for "the ". | `voice/table_live.py:974-981,1392` | 8-24 s | proposed: refuse at once |

Checked and fine:
- The warm worker is used by the voice session (`make_eyes("local")`, warmed at the eyes check).
- The heartbeat handler itself is cheap (a tmpfs write, a 600-gap sort).
- Moving processes judge heartbeat age themselves, so a stalled console can only cause spurious STOPs, not an
  unsafe move.
- feed.py runs in its own process.
- Record writes use `default=str` (numpy scalars).
- The empty transcript, no items, no bin and no table cases each end in a receipt.
- In the eyes venv on this Mac, the first look in a fresh checkout rebuilds the twin model for its MuJoCo version
  (`patch_urdf`, 1.9 s, once per checkout): a one-off, not a per-look cost.

## Commits (branch worktree-agent-ab735534f989da4a8)

- 729a529 eyes_selfcal: one arm out of view no longer crashes the verdict; no fit is not a zero shift
- 63afb8c eyes_look: LOOK NOW's env switches the sweep off (it asked for a head sweep)
- 6e659c6 eyes side sweep: side scenes as the shots land; robot points cache keeps 3 joint sets
- ab1ea64 console: LOOK NOW beside the read loop; Health.procs incremental
- 4c45d3b console: look list / detail in the executor
- ba77515 eyes_look: one worker restart per session before going one-shot
