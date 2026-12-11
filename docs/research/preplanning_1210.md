# Pre-planning: ready plans and the always-ready scene (12-10, Plan 12-10 step 2)

**Goal:** after the words the robot starts moving in ~1-3 s instead of ~30-40 s. Twin and software only; nothing here
touches the robot, the Thor, a safety limit, cap, gap, the motion gate, dead-man, tube or the review's "Keep as they
are" list. Code: `roplay/runtime/g2/ready_plans.py` (the loop and the validity rules), `roplay/runtime/g2/rehearsed.py`
(`rehearsal_inputs` / `run_rehearsal` / `plan_ahead`; `rehearse_pick` uses a claimed plan only when every input matches),
`roplay/voice/table_live.py` (the hooks: claim in the look step, busy / hold / cancel), `roplay/runtime/g2/eyes_look.py`
(`TwinEyes.capture` / `find_kept` / `look_kept`: one frame named for several phrases), the bench
(`roplay/orchestrator/three_twin.py --ready --requests single|order`, `scripts/analysis/preplanning_bench.py`), quick
tests `tests/test_ready_plans.py`.

## Design

**Where the 30-40 s goes today:** after the words, a fresh look of the item (12-15 s warm on the Thor, 24 s with the
side sweep), then its rehearsal (15-25 s; 22 s for today's cube after the 12-11 OpenBLAS fix), then motion. Both are
done while the person waits. While nobody asks for anything the robot has that time.

**Ready plans.** While the session is idle a background loop (`ReadyPlanner`, one thread per session):
1. takes a look of the table (one frame: `eyes.capture`), names every likely word on it (`find_kept`: the order's words
   still to do, the words the person used this session, the eyes' labels, the object library's names) and keeps each
   word that names exactly one thing (not the bin): items, nearest first (the cheapest rehearsals);
2. for each item, names its word on that frame (`look_kept`: the look folder the eyes would write for that phrase, with
   the frame's own capture time -- freshlook judges the frame, not the naming), takes the closer look the look step
   would take (real arm, when the spread needs it), and rehearses the pick + drop exactly as the pick would
   (`RehearsedSkills.plan_ahead` -> `rehearsal_inputs` + `run_rehearsal`, the same code `rehearse_pick` runs) from the
   robot's joints now. Each item gets a plan ending at the start pose (a request of one item) first, then one ending at
   a ready pose by the table (the first item of an order with more to come), when the session uses ready poses;
3. keeps the receipts. When the words name an item, the look step (`TableLive._look_for`) claims its plans
   (`ReadyPlanner.claim`): the ready look named for the person's own words becomes the look (adopted the usual way:
   `RealG2.check_scene`, the mirror, the labels, the drop check's frame) and the pick (`rehearse_pick`) uses the plan
   instead of rehearsing -- if `ready_plans.mismatch` finds nothing different. Otherwise today's path (a new look, a new
   rehearsal), and the pick logs why.

**Validity -- never weaker than a fresh rehearsal now.** A ready plan is used only when the rehearsal the pick would
run now is the rehearsal it already ran:

| rule | how | tolerance and where it comes from |
|---|---|---|
| the look is fresh | the ready look is an eyes look within the profile's `scene_checks.max_look_age_s` (120 s, freshlook) and after the robot's last motion record; no tool that may move anything ran since it (`TableLive._moves`, as the early look's rule) and no system PAUSE. Right before the arm moves the session checks the look again as it always does (`_before_real`) | the profile's one look-age limit (D9) |
| the words name the plan's item | the person's words named on the ready look choose one item, the plan's (by name) | none: exact |
| the scene is unchanged | `scene_diff`: the table, the bin and every camera view always; every item and obstacle near the rehearsed path (or between a camera and it: it could hide space near the path from the unseen-space rule); the plan's item always. Items match by everything the rehearsal reads (shape, kind, mass, friction, their spreads, the position spread, mesh, memory) exactly, and by where / how big within the tolerance | **4 mm** (`MOVED_TOL_M`): the eyes' measured repeat, 4.0 mm p90 of an unmoved item fitted again on another frame (median 0.7 mm, n 48; `scripts/stage_sweep.py repeatability`, docs/roadmap.md Results 12-09). That is one look's scatter; the difference of two looks scatters ~1.4x wider, so this is strict (unmoved items are sometimes re-rehearsed: time, never safety). A box's turn: the same 4 mm at its corner. A camera view's turn: 4 mm at 1.5 m |
| "near the path" | robot geoms the moving joints carry, along the rehearsed trajectory (forward kinematics, up to 1000 samples, each geom's bounding sphere) | the rehearsal's own world gap at this session's cap (gate.rehearsal_gap: 20-26 mm) + half the held item's diagonal + 4 mm + half the largest geom step between samples. Farther than that in both looks, a thing could not have changed the gate's verdict |
| the robot hasn't moved | every joint the rehearsal started from (arms, torso, head) | **0.01 rad** = `rehearsed.START_TOL`, the rule today's path already applies between a rehearsal and the real run (a test pins them equal) |
| the same rehearsal settings | the arms / grip families / torso runs (a widened retry differs), the grip families to avoid, the session speed cap, the start pose to end at, the ending (a plan ending at the start pose may serve an order with more to come: the arm goes home between items, rehearsed; one ending at a ready pose never serves a last item) | exact |
| the same code and profile | `fingerprint`: the loaded rehearsal code (hash), the robot profile as loaded, every `ROPLAY_*` setting, the grip contact model, the grip memory (the robot's grip log and item memory files, this session's grip records) | exact |

Plans are used once; a pick (any tool that may move the robot or the table), a PAUSE, or the look aging past its
relook time drops the look and every plan on it; the loop looks again and re-plans when the session is idle again.

**The always-ready scene.** While idle the loop looks again before the ready look ages out: at the profile's limit less
2x this session's p95 look time (at least 20 s lead; `$ROPLAY_READY_RELOOK_S` to set it). On the new look each plan's
word is named again and its scene compared (`scene_diff` near its path): unchanged plans are kept (confirmed by the new
look), changed ones dropped and rehearsed again.

**Yielding** (the Thor: 3 cores for our jobs, the 26B LLM beside them):
- one rehearsal at a time, each in a forked worker (rehearse_par.Worker) at nice +10 that forks no workers of its own
  (`rehearse_par.free()` is 0 in a worker); no GIL shared with the session's servo thread. Without a worker (no fork, or
  rehearse_par off: the Thor today) the rehearsal runs in the loop's thread (nice +10 on Linux) and forks nothing;
- no new work while a turn runs (`brain.hear`), a tool runs, the arm moves, the hand holds something, the system is
  paused, or for 2 s after the person spoke (`ready_hold`: run.py wires the voice loop's pause / hold; the brain's early
  look for an item does it too);
- the rehearsal in flight is called off at once when the session needs the CPU: its own look or rehearsal, any tool
  that may move the arm, a claim for another item (process mode: SIGKILL to the worker; thread mode: a trace on the
  thread raises at its next function entry -- never between a lock taken and its `try`, where an async exception can
  land). A claim for the item being rehearsed waits for it instead (sooner than a new rehearsal). Looks are never
  called off half-way.

**Setting:** `$ROPLAY_READY_PLANS=1`, console Setup `ready_plans` (on / off, passed as `run.py --ready-plans`).
Default **off**; the twin bench turns it on (`three_twin --ready`).

**What the robot needs first (why it stays off there):** the robot's eyes (`eyes_scene.py`, one phrase per look) can't
name a phrase on a frame they already took; `TableLive.start_ready` refuses with that reason. The warm worker
(`eyes_scene.py --serve`) keeps SAM 3 loaded: it would need to keep its last frame and answer `find` / `look` for a new
phrase on it (the text head only, ~1-2 s instead of a 24 s look). Then naming from the kept frame should be scored on the
stage sweep's naming set (183 phrases) against a fresh look per phrase.

## D8: read back while starting (flag, off)

The review moved D8 to step 2 without a decision, so it is behind a flag, **off**: `$ROPLAY_READBACK_WHILE_MOVING=1`.
With it, when the order is written down and the session says the words are clear -- every ordered word names exactly
one thing on the fresh ready look (none or several: the read-back asks first, as today) and the first item's pick has
a ready plan that passes on an unchanged table (`ReadyPlanner.words_clear`) -- the robot says "Okay: the can." and the
decider fetches in the same turn (`ReadBack.may_start` / `announce`, `tools._order`, `brain.hear`). A "no" or a
correction is then a barge-in: the voice loop's hold stops the arm (A16, unchanged) and the person's words come next.
Otherwise the read-back waits for a yes exactly as today. Not benched (this bench's person answers at once; the gain is
the 2-3 s of the read-back and its answer).

## Results

(filled below)
