# Robot 1's room: semantic navigation T1-T3 in ~15 minutes (nav-find-rehearse, 12-17)

The room: a table, a shelf and a conveyor belt (plus walls), map 4. Every command below ran on the room-1 twin first
(`--fake --room1`: the fake vendor GDK sensing a MuJoCo model of the room, the same code path) and passes there.
Twin numbers: `results/nav_twin/room1_summary.json` (8 full runs, default and `ROPLAY_NAV_TIGHT=1`).

All commands on the Thor: `source roplay/runtime/g2/voice/env.sh`, then `python scripts/nav_robot.py ...` (this branch
deployed). Each stage writes `$ROPLAY_DATA/nav/<time>_<stage>/summary.json` and ends with a `next:` line. A typed
`stop` + Enter stops the base; console PAUSE / STOP and the e-stop work as everywhere.

**Before anything** (as docs/nav_robot_session.md): charger out, battery >= 40 %, someone holding the e-stop (every
drive below is the vendor's normal_navi at its own 0.7 m/s: `--supervised`), arms in the carry pose, the console at
START (the dead-man; else `ROPLAY_NO_DEADMAN=1` with the e-stop in hand), cable-free (else `ROPLAY_NAV_TETHER=1`).
Nobody within 1.5 m of the robot.

| # | min | do (what the user does) | command | pass bar (twin) | on failure |
|---|---|---|---|---|---|
| 0 | 1 | Robot on the home tape (map 4) | `check`, then `reloc --tries 1` | `VERDICT: ready to drive`; reloc within 3 cm / 1 deg | the VERDICT's fix (runbook C0 / row 2) |
| L | 1.5 | Put the **soda can on the table**, ~10-20 cm in from the edge facing home. 0.7 m clear round the robot | `look` | `turned round, a look at every heading` (12 looks, 30 deg apart); look s p95 <= 2.5; look-around <= 90 s (twin 42-45 s); suggested lists **table, shelf, conveyor belt**; `items seen: ['soda can']` | a landmark missing: drive ~1.5 m toward it (console step pad) and run `look` again (suggestions merge), or step-pad to a stand spot facing it and `places teach conveyor`. Wrong ones: reject them in step A. Look over 2.5 s: send summary.json (`look_ms`) |
| A | 0.5 | Read the list, accept | `places suggested`, then `places accept-all` (or `places accept lm2 --as conveyor`, `places reject lm4`) | every line `done`; `places now:` has `table`, `shelf`, `conveyor belt` (+ their `left end` / `right end` / `far side`) | the console's Places page does the same (Suggested places: rename / accept / reject) |
| T1 | 3 | Watch each arrival; tape-measure the base's front bumper to the furniture's edge | `arrive --place table --supervised`, then `--place shelf`, then `--place conveyor` | each `done`; events show `aim: face 0.7x m ahead ...` (the face measured from the stand-off, the final goal put on it) and, after the first, `depart: ... backing 0.25 m out`; **bumper -> edge 5-10 cm** (twin 6.3-8.6 cm: base_link -> face 0.463-0.486 m vs the pick's 0.46); square by eye; no touch; table <= 15 s, the others <= 30 s (twin 11 / 21-26 / 22-23 s) | `aim: no face ...`: the place's own goal stands (the eyes' box, ~2-8 cm out in the twin): send summary.json. `No valid path` twice: the stand-off is boxed in: teach a spot with more room. Touch / scrape: STOP, send it |
| T2 | 1.5 | The can still on the table, seen in step L (**ask >= 30 s after L**, else the memory answers without driving). Robot at the conveyor | `find --item "soda can" --supervised` | `said at once: 'I saw the soda can at the table; let me check there.'`; found (`memory:table`) <= 60 s (twin 18 s); `said at the end: 'The soda can is at the table.'`. It stops at the table's **look spot** (~0.75 m from the edge, not a pick stance) | not found at the table: the frame missed it (send summary.json: `look_ms`, `steps`); found elsewhere: fine if right |
| T3 | 2 | Move the can to the **conveyor belt** (or the shelf's middle deck), where it was never seen | `find --item "soda can" --supervised --forget` (also try `--item coke`: the same can) | found <= 60 s (twin 16-43 s; 6 / 8 found: the 2 misses were one frame missing the can at the right place), said the right place ("The soda can is at the conveyor belt."); it visits the places nearest first | `not_found ... I looked at the table, conveyor belt and shelf`: one look per place (no head turn in find yet): send summary.json; then re-run (a second visit looks again) |
| V | 3 | Optional, the voice session: `ROPLAY_NAV=1 ROPLAY_NAV_REAL=1 ROPLAY_NAV_FIND=1 ROPLAY_NAV_SUPERVISED=1` | say "go to the conveyor", "go to the shelf", "find the soda can", "stop" | the same as T1 / T2 by voice; "conveyor" resolves to the conveyor belt | a place word not known: the log's `I don't know a place called ...` line |

Bring back every `summary.json` of today (small JSON) and the tape measurements of T1.

**Flags.** `ROPLAY_NAV_TIGHT=1` is not needed for T1-T3: it changes only our velocity drives through a narrow gap
(drive_path's squeeze); the arrivals are the vendor's normal_navi plus our plain-mode final approach, and the twin's
numbers with and without it are the same (`room1.json` vs `room1_tight.json`). Turn it on only if the room has a gap under
~0.9 m the robot must pass. No other new flag: everything below is on by default.

**What changed for this (all in the arrive / look / find paths).**
1. `look` (default `--turns 12`): the look-around on the spot, and its suggestions are now **written to the map's
   `landmarks.json`** (before, `look` only printed them: the Places page never had anything to show) and its item
   sightings to `objects.json` (before, a look's sightings were never saved: the session that asked found nothing).
2. `places suggested | accept | accept-all | reject` (no console needed), `find` (the session's own Finder wiring:
   `find.driver_finder`, shared with the voice lane).
3. "conveyor belt" is a landmark word (SAM 3's text prompt; +0.1 s a look), something things sit on (find searches
   it), and "go to the conveyor" resolves (a place whose name has more words than were said resolved to nothing).
4. The eyes' furniture boxes were 10-30 cm too big (depth noise smearing into sparse footprint cells, plus the cells'
   corners): every arrival stood 5-16 cm short of the pick stance. Now 3 points per cell and the cells' centres:
   the twin's sizes within 5 cm.
5. **Aim** at the stand-off: the furniture's near face fitted in the LiDAR (legs + the top's edge, up to 1.0 m) and
   the final approach's goal put 0.46 m from it, square; the dock's low band found no face on any of the three.
6. **Depart**: a drive that starts at a stance (inside the vendor's 0.62 m margin and the base's turning circle) first
   rolls straight back out; in the twin the vendor's first turn on the spot swept a corner into the table.

**What T4 ("clean up the soda can": find -> arrive -> pick -> bin) still needs.**
- After find (it stops at the look spot, ~0.75 m out), a `go_to` of the place it found the can at (find.pass_me does
  this for "pass me"): arrives at the pick stance (twin 0.463-0.486 m from the face).
- The demo-1 pick started from that stance in the same process as the nav lane (`RealG2` pick with the base parked:
  arms and wheels take turns, `base_busy`), the arms from the carry pose to work, the head pitched for the pick's eyes;
  hand the aimed face (distance, angle) to the pick's table model so it doesn't start from scratch.
- Heights: the table 0.75 m (demo-1's), the conveyor ~0.85 m, the shelf's middle deck ~0.75 m behind wire: the stance
  chooser's torso has to reach them (check the real heights).
- A "bin" place (the `bin` landmark word is there; or taught) and the place action, the arms back to the carry pose
  before the base drives again (the driver refuses otherwise).
