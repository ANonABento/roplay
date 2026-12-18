# Navigation sim benchmark in generated rooms (nav-simbench, 12-18)

User, 12-18: a dynamically generated, realistic sim environment from an open dataset of varied rooms; drop the robot
in, it looks around and landmarks things; "go to the conveyor belt": it roughly knows what one is, double-checks,
drives there and parks close. Score language -> location, then pathfinding, then obstacle avoidance; smooth paths
(a person in front: drive straight at them); never run over a box; find the best clearance number by sim testing
(under 10 cm eventually).

Branch `nav-simbench` (from g2-runtime 0e8859bf, not merged). Nothing in the robot's navigation code, the vendor
config or any safety default changed. Everything new is bench code: five modules, one script, one test file.

    python scripts/nav_simbench.py --quick                  # ~2 min on the Mac (3 workers): a smoke scorecard
    python scripts/nav_simbench.py --full --workers N       # the scorecard (default 12 + 12 rooms + the real room)
    python scripts/nav_simbench.py --sweep --workers N      # the clearance sweep
    python scripts/nav_simbench.py --lang                   # language -> place on paraphrases (no sim)
    python scripts/nav_simbench.py --one goto proc 3        # replay one row by its seed, with the driver's log
    python scripts/nav_simbench.py --full --tasks goto --knob cancel_brake=1.0   # an A/B on one physics knob

**Where it ran.** Everything below ran on the Mac with 3 workers. The rlwrld-8 desktop was not reachable: Tailscale
SSH asked for a browser re-auth ("requires an additional check"), which only the user can do. I did not route around
it. The full scorecard therefore uses 8 + 8 generated rooms plus 3 real-room seeds, not 12 + 12, and the sweep uses
3 seeds per cell. Once the desktop is back, keep to at most half its cores (it is shared; check `nproc` and the load
first):

    git bundle create nav-simbench.bundle nav-simbench      # Mac; then scp it to ~/roplay_agents/nav_simbench
    git clone -b nav-simbench nav-simbench.bundle . && rsync data/procthor10k data/robot/nav_1217/map4 from the Mac
    python scripts/nav_simbench.py --full --workers <= nproc/2 --out results/nav_simbench/full.json

## 1. The dataset: ProcTHOR-10k, imported into our twin

About 30 minutes of research, then a decision. The rule: prefer importing layouts into OUR MuJoCo twin (official G2
model, ray-cast Mid-360s, head depth) over switching engines; public downloads only.

| candidate | what it gives | licence / access | verdict |
|---|---|---|---|
| **ProcTHOR-10k** (AI2) | 10k procedurally generated houses as JSON: room floor polygons, walls, door holes, objects with asset id, position and yaw. Bounding boxes from ProcTHOR's `asset-database.json` | **Apache-2.0**. A public GitHub LFS file (`allenai/procthor-10k` val.jsonl.gz, 5 MB) plus `allenai/procthor` databases. No login, no token | **chosen** |
| HSSD-200 (Habitat synthetic scenes) | 211 high-quality scenes, meshes | CC BY-NC 4.0, gated on Hugging Face (accept terms, token) | no: needs a login, non-commercial, meshes |
| Structured3D | 3.5k house designs, layouts and renders | academic and non-commercial, download by request form | no: form, non-commercial |
| iGibson 2.0 / BEHAVIOR-1K scenes | about 50 interactive scenes | assets behind a licence form (encrypted, key by email) | no: form, few scenes |
| Habitat-Matterport 3D / 3D-FRONT | scanned / designed homes | access request; non-commercial terms | no |

Why ProcTHOR fits: it is box-level semantic layout, which is exactly what our twin is built from (house_twin.Solid
boxes, tables as a top on legs). One house imports in milliseconds, has every object labelled, varies a lot (545 of the
1000 val houses have at most 4 rooms and 90 m², the bench's filter), and the licence is clean. Downloaded data lives
in `data/procthor10k/` (never committed), read with `python -I`. The URLs are in the module doc of `simbench_rooms.py`.

**What an import keeps or changes** (simbench_rooms.py):
- Rectilinear room polygons are cut into rectangles. Each wall line is kept once, 10 cm thick, with door holes and a
  lintel.
- Doors are **narrowed to 0.75-0.90 m** (ProcTHOR's are 1-2 m), as asked. The house's front door to outside is dropped.
- Objects keep their bounding box and yaw. Tables, desks, chairs and stools become a top on legs, so the LiDAR sees
  under them. Wall decor and small things on surfaces are dropped.
- The three stations: the house's largest dining table or desk becomes THE table (the chairs at its working side are
  pushed away), and its shelving becomes the wire shelf. The conveyor belt (3.0 x 0.6 m, top 0.85 m), and the shelf or
  table where the house has none, go against free walls with 1.3 m of free floor in front.
- Doorways keep 1 m clear each side. A crowded house has the furniture on the way to a station moved out (counted in
  `notes`).
- Clutter: 2-4 **low boxes, 6-30 cm** (half of them on the line from home to a station) and 0-2 tall boxes.
- People: 1-2 standing (off the straight routes), plus the tasks' walker.
- The same rules also make **our own procedural rooms**: one room 5-8 x 4-7 m, or two joined by a 0.75-0.90 m door,
  plus a sofa, a cabinet and an armchair (the twin detector's mislabel distractors).
- Every room comes from one integer seed (a test checks that) and is cached in `data/nav_simbench_cache/`. About 20 %
  of the small ProcTHOR houses fit no 3 m conveyor; those give way to the next house, deterministically.

## 2. The bench (what runs, what is modelled)

`simbench_world.Rig` puts a generated room in the MuJoCo twin and drives it with **the robot's own code**:
real_nav.RealNavDriver (PoseWatch, LidarGuard / watch.ObstacleWatch, smooth, the turn guard, the squeeze, arrive,
dock), over vendor_nav.VendorNav, over fake_vendor's GDK. The floor watch (floor_watch.FloorWatch, on by default on
the robot) reads head depth frames rendered at the drive pitch. Both Mid-360s are ray cast with the profile's mounts
and 2 cm range noise. The landmark rig looks through the head camera model (room1_twin.twin_rig, the robot-faithful
look). Follow's person comes from the head, with the robot's measured miss rates by range (smooth_twin), plus the
LiDAR's torso clump. The sensors are the head depth camera and the two LiDARs only, no wrist cameras.

Measured physics (Knobs): every stop slows at **0.5 m/s²**, and every twist reaches the wheels **0.15 s** late. The
vendor's own normal_navi slows to its goal on its own profile (it arrives within cm, robot 12-15). The fake vendor's
smart-mode envelope is SMART_SIDE_GUESS (0.13 m a side).

What the fake vendor's planner knows: walls, furniture, standing people, and boxes of at least 10 cm (its 3-D costmap
keeps 0.06-2.0 m). It does not know walking people or boxes under 10 cm; only our floor watch can see those.

The bench also reports where it is the fake, not the robot. See failure mode 1's open question, and §6.

Tasks: `goto` (look around at home, accept the suggestions, then each station by a paraphrase), `explore_go` (the
station in another room: frontier exploration with the landmark rig looking, then go there), `follow` (a person
leads), `doorway` (drive_path through a 0.75-0.90 m door, flag off and `ROPLAY_NAV_TIGHT=1`), `giveway` (a person
walks at the robot and steps to their right to pass).

Metrics, all from the truth and named as in scripts/nav_scorecard.py where it has a name:

| metric | meaning |
|---|---|
| success | per task (below) |
| spl | success x shortest / max(driven, shortest). The shortest path comes from a grid Dijkstra keeping the base's centre 0.36 m from everything |
| path_ratio | driven / shortest |
| min_clear | footprint to anything |
| min_clear_obst | footprint to anything but the target station |
| contacts | contact events; the bar is 0 |
| box_runovers | contacts with a low box; the bar is 0 |
| stalls, replans | counted from the drive's events |
| wiggles_per_m | base yaw-rate sign flips over 0.05 rad/s, per metre |
| wheel_revs_per_m | steering reversals per metre, velocity mode only |
| t | sim seconds |

goto success means: `done`, parked 0.46 ± 0.10 m off the right station's face, square within 10°, no contact.

## 3. Scorecard for the current code (g2-runtime 0e8859bf, default flags)

The run: `--full --proc 8 --procthor 8 --workers 3` on the Mac, 11 min wall. The rows are in
`results/nav_simbench/full_mac.json`; the summary covers the 16 generated rooms.

| task | ran | success | spl | path_ratio | min_clear | contacts | box_runovers | stalls | replans | wiggles/m | t (s) | statuses |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| look (at home) | 16 | 1.00 | | | 0.27 | 0 | 0 | 0 | 0 | 0 | 49 | done 16 |
| **goto** (by paraphrase) | 48 | **0.31** | 0.34 | 0.91 | -0.14 | **16** | **3** | 0 | 0.42 | 0.29 | 20 | done 16, blocked 22, unseen 9, unresolved 1 |
| explore_go | 9 | 0.00 | 0 | 0.38 | -0.05 | 1 | 1 | 0 | 0 | 0.15 | 111 | blocked 5, unseen 4 |
| follow | 12 | 0.00 | | 0.26 | -1.0 | **7** | **5** | 1.6 | 0 | 1.41 | 43 | stopped 12 (the time limit) |
| doorway (default) | 5 | 0.00 | | | 0.16 | 0 | 0 | 3.8 | 0 | 0.92 | 13 | blocked 5 |
| doorway (`ROPLAY_NAV_TIGHT=1`) | 5 | 0.20 | | | 0.09 | 0 | 0 | 6.6 | 0 | 1.01 | 57 | done 1, blocked 2, failed 2 |
| giveway | 5 | 0.60 | | | 0.05 | 0 | 0 | 1.0 | 0 | 0.29 | 16 | done 5 |

How to read it:
- **goto, when it gets there, gets there well.** 15 of the 16 `done` arrivals parked within 0.46 ± 0.10 m of the right
  face (0.46-0.48 m typically), square within 1°. pick_ready (±5 cm) held in 42 % of the driven gotos.
- **Language -> place was never the problem.** The resolver understood 48 of 48 paraphrases. The lane's
  `PlaceMap.resolve` would have understood 16 %. The 1 `unresolved` is a true tie: two "tables", one of them a sofa the
  twin detector consistently mislabels.
- **Stations in another room are not seen from home** (9 of 48). explore_go found the station in 5 of 9 rooms (in
  27-79 s), and the go_to after that was blocked.
- **follow** led the person in the right direction: 11° mean bearing error while moving, so it does drive at them.
  But it was in `following` only 31 % of the time, ended 1.6 m from them on average, and 5 of 12 runs touched
  something.
- **giveway**: no contact. The robot held still or slowed in 73 % of the ticks the person was within 1.4 m ahead.
  2 of 5 runs let the person within 15 cm (min 4.5 cm).
- Wheel reversals per metre (velocity tasks) are dominated by holds on the spot: 67 /m for follow, 250 /m at doors.
  This is the 12-18 "wiggle", visible here too.
- Skips: follow and giveway need an open line from home; doorway needs a free approach with 0.62 m clearance. These
  were skipped in 4-11 crowded rooms.

**Robot 1's real room (map 4), 3 seeds** (`results/nav_simbench/room1real.json`):
- look: all three landmarks found, 0 false.
- goto: **8 of 9 done and graded success**, 0 contacts. Parked 0.460-0.479 m off the faces, SPL 0.77, 12-20 s each.
- 1 blocked: shelf, seed 0, "something 0.46 m ahead".
- follow and giveway were skipped: there is no 2 m open line from home in that room.

This is far better than the generated rooms because the room is open, has no low boxes on the routes (the clutter
keep-outs fill a small room) and no doors.

**The twin room vs the real map** (`simbench_room1.compare_twin()`, measured from map.pcd):

| what | room1_twin | map 4 | mismatch |
|---|---|---|---|
| west wall | x -2.00 | x -2.87 | **87 cm** (the twin's is inside the room) |
| north wall | y 3.50 | y 1.55 (stepping to 1.35 at x 0-1) | **195 cm** |
| south wall | y -3.50 | y -2.00 / -2.23 / -2.62 (stepped) | **150 cm** (at the west part) |
| east wall | x 5.00 | none: open past a 0.55-0.92 m surface at x 1.82 | **318 cm** |
| room size | 7.0 x 7.0 m | 4.7 x 3.8 m | |
| table centre | (2.20, -0.60) | (1.03, -0.20) | **117 cm** in x, 40 cm in y |
| table near face | x 1.80 | x 0.71 | **109 cm** |
| table size, top | 0.8 x 1.2 m, 0.75 m | 0.65 x 1.23 m, **0.87 m** | depth 15 cm, top 11 cm |
| conveyor belt | along the north wall at y 3.15 | not identifiable in the map | stands **160 cm outside** the real room |
| shelf | by the east wall at x 4.73 | not identifiable | **290 cm** beyond the open east side |

The one flat top in the map is where the runbook's table is (0.57-0.97 m ahead of home), but its 0.87 m height is the
conveyor's. Someone should check it on the robot. room1_twin.py itself is not changed (another session's file); its
room should be rebuilt from map 4 (`simbench_room1.room1_real` does that for the bench).

Map reading: grid_map_info.txt "20 / 200 200 / 1092 750" means **20 cells per metre** (0.05 m cells, not 20 mm), the
origin pixel counted from the top-left, and the image size. That alone leaves the grid 11 cm off the point cloud
(median). A fitted shift of (-0.20, -0.175) m brings it to 0.7 cm (p90 3 cm). Grid cells the cloud doesn't back were
dropped: a cluster 0.2-0.9 m front-left of home, probably the operator during mapping, which put the base in contact
at its own start.

## 4. Top 3 failure modes (each with the seeds to reproduce)

**1. Contacts after our watch cancels normal_navi at 0.7 m/s.** 14 of 38 driven gotos ended in contact (16 contacts,
3 low-box run-overs). In 9 of them the pattern is the same:
- the watch sees something 0.41-0.51 m ahead and cancels;
- the base then rolls **0.42-0.56 m** straight on at the measured 0.5 m/s², with 0.15 s latency, into it.

Two things combine. The watch's stop band at the vendor's 0.7 m/s (0.68 m, no latency term) is barely the braking
distance. And on a curving route the straight strip sees furniture late, as the route turns along it.

The decisive unknown is how hard a *cancelled normal_navi* brakes. The 0.48-0.57 m/s² measured on the robot is for
velocity mode. The same 38 gotos with the cancel stop at 1.0 m/s² had **1 run with contact** instead of 14, and
success went from 0.39 to 0.42 (`goto_cancelbrake1.json`).

Reproduce:
- `--one goto proc 4` (table: rolled 56 cm)
- `--one goto procthor 14` (shelf and conveyor)
- `--one goto proc 7` (conveyor: a low box, rolled 53 cm)

To do: measure the normal_navi cancel stop on the robot (one supervised drive, cancel at 0.7 m/s) before any further
supervised 0.7 m/s go_to near furniture.

**2. go_to gives up instead of going round.** 22 of 38 driven gotos ended `blocked`:
- our watch 11, with a box or furniture 0.4-0.6 m ahead near the route or the stand-off;
- the floor watch 5 (a low box on the route);
- the fake vendor's collision wait 6.

go_to holds 5 s, resends at most 3 times and stops. It never replans round (the replanning core is behind
`ROPLAY_NAV_REPLAN`, off).

One hypothesis is that `_watch` measures `remaining` from base_link while the strip runs from the bumper, so things
just past a stand-off count. I checked it and it is not the cause: an A/B with the bumper's remaining took blocked
from 24 to 22.

Reproduce:
- `--one goto proc 2` (table)
- `--one goto procthor 544` (conveyor)
- `--one goto procthor 4` (low box)
- explore_go: `--one explore_go procthor 4` (found the shelf in 27 s, then blocked by a low box)

**3. follow drives over low boxes and into furniture, and loses its person.** 0 of 12 successes. 7 runs had contact,
5 of them low-box run-overs:
- in procthor 1 it touched the same 6-30 cm box 4 times;
- in proc 7, `follow: blocked (hold gap, 0.17 m ahead), no heading clears it` came before the run-over;
- proc 5 and procthor 13 ran into furniture.

It was in `following` only 31 % of the time (holding or searching the rest). FollowController's turns and the planned
follow's handover sweep the footprint where the floor watch has no fresh frame: the head looks at the person, not the
floor.

Reproduce:
- `--one follow procthor 1`
- `--one follow proc 7`
- `--one follow proc 5`

Also worth knowing:
- **Doors.** Default 0 of 5, as nav_doorway predicts: the smart mode's envelope holds at the jambs. Tight 1 of 5: a
  stall-triggered squeeze flips back to the smart mode 0.5 s later, because our model of the vendor's envelope sees no
  narrowing (`--one doorway proc 1 --variant tight`, a 0.80 m door). The squeeze's elbow strip (0.374 m half width)
  with 2 cm LiDAR noise holds at 0.80 m doors.
- **The sofa as a "table".** A consistent mislabel becomes a place; the resolver asks instead of guessing
  (`--one goto proc 0`).

## 5. Clearance sweep (a recommendation, no default changed)

The knob, our margins set to one value m:
- watch.SIDE_MARGIN, watch.STOP_MARGIN and real_nav.STOP_MARGIN;
- smooth.HOLD_GAP (today 0.45 m: the smart mode's stop-short, the number the robot keeps today);
- the squeeze's side margin and hold gap.

The fake vendor's own check was **off**, so our layer is the only stop (the worst case). Speed was our 0.3 m/s
ceiling. The sweep covered noise x1 / x2 (LiDAR range sigma 2 / 4 cm, depth noise doubled) and latency 0.15 / 0.30 s.

Scenes:
- a low box ahead (11-28 cm);
- a tall box ahead;
- a box beside the way at m + 0-4 cm;
- a person stepping in 0.6-1.2 m ahead of the bumper;
- a door 0.66 + 2 (m + 2 cm) wide.

3 seeds per cell, 360 runs (`results/nav_simbench/sweep_mac.json`).

**Collision rate: 0 in all 360 runs.** That covers every margin from 0.15 down to 0.05, both latencies, both noises,
and 0 low-box run-overs (the closest low box 0.10 m).

What the margin buys (noise x1; least gap over the seeds, m, latency 0.15 / 0.30):

| margin m | stop gap, tall box ahead | person steps in | passing a box beside (gap) | box-beside passes | door passes |
|---|---|---|---|---|---|
| default (0.05 side, HOLD_GAP 0.45) | 0.48 / 0.47 | 0.42 / 0.41 | 0.05 | 0 / 6 | 0 / 6 |
| 0.15 | 0.24 / 0.19 | 0.19 / 0.15 | 0.16 | 2 / 6 | 0 / 6 |
| 0.10 | 0.18 / 0.17 | 0.14 / 0.11 | 0.11 | 2 / 6 | 0 / 6 |
| 0.08 | 0.20 / 0.13 | 0.12 / 0.09 | 0.08 | 4 / 6 | 0 / 6 |
| 0.06 | 0.17 / 0.11 | 0.10 / 0.05 | 0.07 | 2 / 6 | 1 / 6 |
| 0.05 | 0.14 / 0.12 | 0.09 / 0.06 | 0.05 | 0 / 6 | 1 / 6 |

Noise x2: still 0 contacts, but the robot mostly stops moving. In 13-60 % of the runs it never drove 0.2 m, held by
"something low": floor-watch phantoms from the doubled depth noise. Passing anything at x2 noise: 0 of 72.

The curve, then. Safety does not limit the margin down to 0.05 m at ≤ 0.3 m/s in this sim. False holds do:
- a box beside the way passes only when it is about 4 cm further out than the side margin (2 cm LiDAR noise and the
  10 % quantile on a face);
- doors need the squeeze;
- the depth noise floor decides whether the floor watch can work at all.

Recommended steps, the user's call (each step: the sim scorecard, then one supervised robot run):
1. **HOLD_GAP 0.45 → 0.15** in plain-mode drives only (smart mode: the vendor itself holds at 0.35-0.40, so lowering
   ours changes nothing there; nav_doorway). Sim: stops 0.15-0.24 m short, 0 contacts.
2. **0.10**: stops 0.11-0.18 m short, a person stepping in 0.11-0.14 m.
3. **0.06-0.05 side and stop margins**: stops ~0.05-0.15 m short, which meets "under 10 cm". Before this step, measure
   the head depth noise on the robot: at twice the twin's depth noise the floor watch freezes the base. And add the
   15 cm of latency travel at 0.3 m/s to the watch's stop band (the default band has no latency term; the sim stayed
   safe through the HOLD taper).

Preconditions for all of these: our 0.3 m/s ceiling, and failure mode 1 settled. At the vendor's 0.7 m/s no margin
below the braking distance is safe.

## 5b. Language -> place (place_words.py)

`place_words.resolve(text, places, landmarks, robot_xy)` works in steps:
1. strip the request ("could you please head over to the ..., thanks");
2. a place's own name;
3. SYNONYMS ("assembly line", "rack", "workbench");
4. fuzzy, for STT slips ("convair belt", "tabel");
5. two places of a kind: a qualifier picks one ("near the shelf", "nearest", "far"), else the landmark memory's
   evidence (hits x hit ratio, 2x needed), else it asks ("Which table: ...?");
6. a kind seen but not accepted: its suggestion's stand spot, flagged `check` (go there and look again).

Not wired into the nav lane; `PlaceMap.resolve` stays.

`--lang` (`results/nav_simbench/lang.json`):

| set | resolver | baseline (`PlaceMap.resolve`) |
|---|---|---|
| held-in, 24 paraphrases | 100 % | 38 % |
| held-out, 14 phrases (words outside its vocabulary, and 3 "don't know" ones) | 93 % (missed "go stand by the storage") | 36 % |
| two tables with qualifiers, 5 cases | 5 / 5 (including the ask) | n/a |
| in the bench's own gotos | 48 / 48 | 16 % |

## 6. Caveats (what is the fake, not the robot)

- **normal_navi is fake_vendor's model**: a grid planner keeping 0.62 m from what it knows, a 0.25 m collision stop,
  a 5 s wait. The real vendor's MPPI slows near things and replans round them. The `blocked` counts are therefore
  likely pessimistic, and the contact counts depend on the cancel brake (failure mode 1).
- The depth noise model (σ = 0.004 r²) and the twin detector's error rates are GUESSES from house_twin and detect.py.
  So are people as boxes and walkers that step aside.
- Runs are thread-timed (a sim clock at 4x the wall), so a replay differs slightly. The rooms are exact by seed; the
  outcomes vary a little. Mac CPU contention (watchdog stalls 20-70 per follow) stretches the timing.
- A bug I found in my own bench and fixed before these numbers: the walker parked 1 km away made the depth render's
  far plane huge and every depth pixel garbage, so the floor watch was blind. It is now parked 1 m outside the house.

## 7. Files

- `roplay/runtime/navigation/simbench_rooms.py`: the generator (ProcTHOR import, procedural rooms, stations,
  clutter, doors, people, cache).
- `roplay/runtime/navigation/simbench_world.py`: BenchSim, BenchWorld (brake, latency, noise, vendor knobs),
  Walker, Monitor (truth metrics), Rig.
- `roplay/runtime/navigation/simbench_room1.py`: robot 1's room from map 4, plus `compare_twin()`.
- `roplay/runtime/navigation/place_words.py`: language -> place.
- `scripts/nav_simbench.py`: tasks, metrics, --quick / --full / --sweep / --lang / --one.
- `tests/test_nav_simbench.py`: 17 tests (the generator's rules and reproducibility, the resolver).
- Results in `results/nav_simbench/`: full_mac.json, room1real.json, goto_cancelbrake1.json, sweep_mac.json,
  lang.json.
- Data, never committed: `data/procthor10k/` (val.jsonl.gz, asset-database.json, the licences),
  `data/robot/nav_1217/map4/` (a copy), `data/nav_simbench_cache/`.
