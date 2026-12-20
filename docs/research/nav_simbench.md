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

## 8. nav-goto2: making go_to pass the bench (12-18 night)

Branch `nav-goto2` (from g2-runtime 59c6fadf, g2-runtime merged in twice: the floor-watch fixes ab0b2bbb and
nav-overnight 7f3e5192). Not merged, not pushed. All full runs on the NVIDIA Spark (`--full --proc 8 --procthor 8
--workers 4`, 16 generated rooms + 3 real-room seeds, ~5 min for the default code, ~20 min with the flags); the
Mac only for single seeds and the tests.

**Noise first.** The same code (g2-runtime) scored twice on the same seeds: goto 0.312 then 0.271 success, 8 then 3
contacts, doorway tight 1 then 2 of 5. The bench's rooms are exact by seed, but the runs are thread-timed. So one
full run moves goto success by about ±0.05 and contacts by a few; differences smaller than that are noise.

### What changed, and behind which flag

| change | flag | default |
|---|---|---|
| **Clearance speed law**: `v <= -A·LAT + sqrt((A·LAT)² + 2A(gap - margin))`, A = 0.5 m/s², LAT = 0.15 s, replaces `Limits.v_for_room` (1.0 m/s², no latency) wherever our velocity loops cap the speed by what is ahead (path_follow, the replanning loop) | `ROPLAY_NAV_CLEAR=0` = old | **on** (never faster than before; every row better or equal, below) |
| **Latency in the watch's stop band**: + v·0.15 s on the default band (at 0.7 m/s: 0.68 → 0.785 m). `watch.stopping_distance` itself, the floor reach, the gaze cap and the floor card are unchanged | same flag | **on** |
| Squeeze (tight mode): the body hold's strip allows for the LiDAR noise (BODY_SIDE − SENSE_ERR = the elbows' own width): 0.80 m doors held every squeeze | `ROPLAY_NAV_TIGHT=1` (as before) | (tight mode only) |
| Squeeze: a squeeze the vendor's stall started stays plain until the body is through (STALL_THROUGH_M 1.39 m from where it began); before, it went back to the smart mode 0.5 s later (`doorway proc 1 --variant tight`) | `ROPLAY_NAV_TIGHT=1` | (tight mode only) |
| go_to **goes round** a block: normal_navi blocked (our watch, a low box in the floor watch, the vendor's collision wait) → back off 0.3 m if the blocker is just ahead → a spot along the station's face away from the blocker → `go_around` (the replanning core, smart velocity mode at 0.3 m/s, the squeeze on for doors, the route keeping the smart envelope's 0.51 m where it can, the speed capped by that envelope's gap so the vendor never holds us) to a **lead-in** (the face HOLD_GAP + 0.10 m ahead of the bumper) → our final approach. Held by the place itself within 0.8 m of its spot: the approach from there | `ROPLAY_NAV_GOTO2=1` | off |
| The arc watch (the footprint swept along the measured curvature, not the straight strip) | `ROPLAY_NAV_ARC=1` (with GOTO2=1) | off (no gain) |
| The whole go_to drive by our planner, no normal_navi | `ROPLAY_NAV_GOTO2=planned` | off |
| Seek a station not seen from home: the landmark memory, then a short exploration with the landmark rig looking, the squeeze on; the bench's goto calls it for `unseen` rows | `ROPLAY_NAV_SEEK=1` | off |
| place_words in NavTools.go_to; asks "Which table: ...?" on a tie (Receipt refused, `data.ask`) | `ROPLAY_PLACE_WORDS=1` | off |
| room1_twin rebuilt from map 4 (simbench_room1: walls from the grid the cloud backs, the table from map.pcd, **its 0.87 m top unconfirmed -- it may be the conveyor**; conveyor and shelf placed by the generator); the old 7 × 7 m room behind the flag; tests that need it use `room1(old=True)` | `ROPLAY_ROOM1_OLD=1` = old | map 4 |
| Bench fix (orchestrator): the follow task's lead walker walks round the robot like the polite one (it waited at 0.75 m and deadlocked with the no-blind-reverse rule) | `ROPLAY_BENCH_LEAD_PASSES=0` = old walker | fixed |

Files: `roplay/runtime/navigation/goto2.py` (new), `seek.py` (new), `real_nav.py` (go-to paths: `arrive_at`,
`_goto_leg`, `_curvature`; `go_around(prefer=)`; the replanning loop's speed law and envelope cap; `tight_now`),
`watch.py`, `path_follow.py`, `replan.py` (`RoutePlanner.prefer`), `smooth.py`, `nav_tools.py`, `room1_twin.py`,
`simbench_room1.py`, `simbench_world.py` (the walker), `scripts/nav_simbench.py` (the seek hook), tests
`tests/test_nav_goto2.py` (11), `test_room1_nav.py` (old room). Not touched: follow.py, follow_avoid.py,
person_tracker.py, nav_gaze.py, the safety / gate / rehearsed / tools / skills files, real_g2 / table_live / brain /
home.py, vendor config, speed caps.

### Before → after (16 generated rooms; the real room below)

before = g2-runtime 7f3e5192 (`goto2_before_7f3e5192.json`); after (defaults) = this branch, flags off
(`goto2_after_defaults.json`); after (flags) = `ROPLAY_NAV_GOTO2=1 ROPLAY_NAV_SEEK=1` (`goto2_after_flags_round.json`).

| task | run | success | contacts | box run-overs | min_clear | path_ratio | wiggles/m | t (s) | statuses |
|---|---|---|---|---|---|---|---|---|---|
| goto (48) | before | 0.271 | 3 | 2 | -0.097 | 0.74 | 0.26 | 15.0 | done 13, blocked 24, unseen 9, failed 1, unresolved 1 |
| goto | after, defaults | **0.333** | **1** | **0** | -0.026 | 0.79 | 0.29 | 16.1 | done 16, blocked 23, unseen 9 |
| goto | after, GOTO2+SEEK | 0.312 | 4 | 4 | -0.027 | 0.96 | 1.26 | 51.4 | done 16, blocked 18, failed 5, unseen 8, unresolved 1 |
| goto | after, GOTO2+SEEK v2 (+ spot shift) | 0.292 | 5 | 5 | -0.106 | 1.01 | 1.67 | 64.3 | done 16, blocked 18, failed 8, unseen 6 |
| explore_go (9) | before | 0.0 | 0 | 0 | 0.076 | 0.54 | 0.18 | 107 | unseen 5, blocked 4 |
| explore_go | after, defaults | 0.0 | 0 | 0 | 0.097 | 0.49 | 0.18 | 100 | unseen 5, blocked 4 |
| explore_go | after, GOTO2+SEEK | 0.0 | 1 | 1 | -0.038 | 0.64 | 3.08 | 135 | unseen 5, blocked 3, done 1 (graded off the face) |
| explore_go | after, GOTO2+SEEK v2 | **0.111** | 1 | 1 | -0.038 | 1.12 | 1.15 | 129 | unseen 5, done 1, failed 2, blocked 1 |
| doorway default (5) | before | 0.0 | 0 | 0 | 0.164 | | 1.16 | 11.7 | blocked 5 |
| doorway default | after, defaults | 0.0 | 0 | 0 | 0.164 | | 0.93 | 11.3 | blocked 5 |
| doorway tight (5) | before | 0.4 | 0 | 0 | 0.071 | | 0.60 | 36.1 | done 1, blocked 3, failed 1 |
| doorway tight | after, defaults | **0.8** | 0 | 0 | 0.047 | | 0.99 | 45.9 | done 3, blocked 1, failed 1 |
| giveway (5) | before | 0.6 | 0 | 0 | 0.041 | | 0.32 | 14.6 | done 5 |
| giveway | after, defaults | 0.6 | 0 | 0 | 0.049 | | 0.49 | 14.6 | done 5 |
| look (16) | both | 1.0 | 0 | 0 | 0.268 | | 0 | 47 | done 16 |

Real room (map 4, 3 seeds): goto 8 of 9 in every run (before, defaults, flags), 0 contacts; t 17.2 → 17.3 s
(defaults), 23.7 s (flags).

Reading it:
- **The defaults carry the gain.** The latency term makes the watch cancel the 0.7 m/s drive at 0.58-0.74 m instead of
  0.44-0.60 m: contacts 3 → 1, low-box run-overs 2 → 0, and goto success 0.271 → 0.333 (+6 points: about one noise
  width, so "up", not "clearly up"). The one contact left: `--one goto procthor 6` (shelf), cancelled at 0.66 m and
  still rolled 0.53 m into furniture: at the assumed 0.5 m/s² a 0.7 m/s cancel needs 0.6 m plus the latency, and the
  thing came into the straight strip inside that.
- **Doorway tight 0.4 → 0.8**: the body-hold noise fix and the stall-started squeeze (proc 1, the brief's seed, now
  passes). Default doorway stays 0 of 5 by design: the smart mode's envelope (~0.96 m) is wider than the doors.
- **GOTO2 (go round) does not pay yet**: of ~20 blocked drives it rescued ~4 (v2, with the spot moved along the
  face away from the blocker: the same; explore_go's first success, 1 of 9, procthor 5), and it added 3-5 low-box
  run-overs, all
  while going round a low box that the cancel's roll had left 5-10 cm ahead (`--one goto proc 7`, conveyor;
  `procthor 1`, table). The way round is usually held again by the same thing near the stand spot and ends with the
  ask after 30 s. Kept behind the flag, not recommended.
- **Seek (explore until seen) does not find**: 0 of 8 unseen stations found in 100-420 s, even with the squeeze on
  for doors. Exploration from home mostly never gets through the doorway (the explorer's own drives). Kept behind
  the flag.
- **`planned`** (the whole drive in velocity mode at 0.3 m/s, the brief's speed law end to end): first version 0.333
  success with 7 contacts and 3.3 wiggles/m (`goto2_planned_v1.json`); the last version (envelope cap, lead-in,
  squeeze) 0.229 with 5 contacts, 6.9 wiggles/m, 82 s a goto, real room 7 of 9 (`goto2_planned_v3.json`). In this
  twin the smart mode's envelope holds a velocity drive near furniture over and over (the ladder's replan / back up /
  ask), and every hold is a stop and a re-steer: not human-like, slower, and no safer than the vendor's own drive.
  Not recommended; the normal_navi lane with the latency band stays the go_to.

### Language -> place in the lane (step 5)

`ROPLAY_PLACE_WORDS=1`: NavTools.go_to resolves the words with place_words (the landmark memory from landmarks.json
beside the PlaceMap). Two places of a kind and no qualifier: go_to answers with the question ("Which table: the table
or the table 2?"), never a guess. `--lang` unchanged: held-in 100 % (baseline 38 %), held-out 93 % (36 %), two tables
5 / 5. Off by default: the lane resolves as before.

### The second gate: scripts/nav_scorecard.py (recorded robot runs + twins), defaults

`results/nav_scorecard/goto2_default.json` vs `final_1218.json`: every real-run and smooth/replan metric equal to
the baseline card (the FAILs it shows are the baseline's own: cmd/desire 0.79, turn holds 20, a track jump, give-way
settle 0.95 m). **room1 is worse -- on purpose: it is a different room now.** On map 4's room T1 is 16 / 24 done,
T2 6 / 8, T3 3 / 8 (the old 7 × 7 m room: 24 / 24, 8 / 8, 8 / 8). With `ROPLAY_ROOM1_OLD=1` the gate passes
(`goto2_default_oldroom.json`: 24 / 24, 8 / 8, 8 / 8, 0 contacts). The real room is 4.5 × 3.2 m inside its walls with
the generator's conveyor and shelf against them: that is the new finding, and the room1 baseline card should be
re-taken on it.

### Tests

`tests/test_nav_*.py`, `test_real_nav.py`, `test_navigation.py`, `test_room1_nav.py`, serially: 305 passed, 1 skipped
on the Spark (3d9780d3, `ROPLAY_TWIN_STALE_OK=1`: the worktree's g2.xml is older than g2_model.py); the final
commit's test_nav_arrive 9 / 9 three times there. On the Mac (final commit, load 9-65): 317 passed, 3 failed -- the
two `test_the_1215_home_*` (the fake's overspeed check reads 0.90-0.95 m/s) and one test_real_nav fake stage. The
same two test_nav_arrive tests fail on the Mac on g2-runtime 7f3e5192 itself (a `git archive` copy) and pass on the
Spark: load / timing, not this branch; the bars are not loosened.

### The follow bench fix (orchestrator 12-18)

The lead walker (follow task) now walks round the robot the way the polite one does (`Walker.LEAD_PASSES`;
`ROPLAY_BENCH_LEAD_PASSES=0` = the old walker). Before → after, this branch's defaults, same seeds
(`goto2_follow_giveway_oldwalker.json` vs `goto2_after_defaults.json`):

| task | walker | success | contacts | run-overs | min_clear | path_ratio | t (s) | statuses |
|---|---|---|---|---|---|---|---|---|
| follow (12) | old (waits at 0.75 m) | 0.0 | 0 | 0 | 0.060 | 0.19 | 40.5 | stopped 10, failed 2 |
| follow | goes round | 0.0 | **23** | 2 | -0.039 | 0.02 | 42.1 | stopped 11, failed 1 |
| giveway (5) | (polite: unchanged) | 0.8 / 0.6 | 0 | 0 | 0.13 / 0.05 | | 17.4 / 14.6 | done 5 (noise) |

The deadlock is gone, and the fixed bench shows a **follow failure that is real or is the walker's -- not settled**:
21 of the 23 contacts are with the walker itself as it passes the robot (8 of 12 runs), e.g. `--one follow proc 7`
(contacts from 2.2 s, the robot's pose moving 7 cm while in contact) and `--one follow procthor 1` (seed 0: from
8.9 s). The walker keeps 0.75 m centre to centre and passes 0.95 m off the robot's centre, so a contact needs the
robot to move or turn toward the passing person (its corners sweep 0.52 m). In both runs the follow loop was in
`following` only 1-2 % of the ticks (the old walker: also 1-2 % in most seeds), so the person often isn't held as
the target while they walk close past. No follow code was changed (nav-overnight owns it); whoever owns follow should
replay those two seeds with the tick log.

### Remaining failures (with seeds)

1. **Cancel-roll contacts at 0.7 m/s** (1 left in the defaults): `--one goto procthor 6` (shelf). At the assumed
   0.5 m/s² + 0.15 s a cancelled normal_navi needs ~0.75 m; anything that enters the straight strip nearer than that
   (a route curving past furniture, a low box the floor watch confirms late: seen 0.58-0.74 m ahead) is touched.
   Fixable only on the robot side of the unknown: measure the cancel brake (test 1 below). At 1.0 m/s² the same bench
   had 1 contact in 38 (§4).
2. **Blocked near the stand spot** (23 of 48 gotos): our watch at 0.54-0.74 m (14), the vendor's collision wait (6),
   both near the station or a low box by it: `--one goto proc 2` (table), `--one goto proc 4` (table, conveyor),
   `--one goto procthor 14` (shelf, conveyor), `--one goto proc 7` (both: low boxes). GOTO2's way round rescues few:
   it is held again by the same thing (`--one goto proc 4` conveyor with GOTO2=1: marked twice, asked, blocked).
3. **Stations in another room** (9 of 48 unseen; explore_go 0 of 9): `--one goto proc 1` (conveyor, shelf), `--one
   goto proc 3` (shelf), `--one explore_go procthor 13`. The doors (0.75-0.90 m) are narrower than both the vendor's
   planning margin (0.62 m a side of the centre) and the smart mode's envelope (0.96 m): normal_navi can't plan
   through, our velocity drives need the squeeze, and the seek's exploration didn't get through either.
4. **Doorway tight**: `--one doorway procthor 1 --variant tight` (scenario procthor:4, a 0.764 m door: no passage for
   our 0.748 m body strip with 2 cm noise; the vendor holds, squeezes 0) and `--one doorway procthor 2 --variant
   tight` (0.817 m: failed on time). Default doorway 0 of 5 by design (smart-mode envelope).
5. **room1 on map 4** (nav_scorecard): T1 16 / 24 -- the real enclosure is small; the conveyor and shelf positions are
   the generator's guesses until someone measures them.

### Robot tests for the morning (supervised, someone at the e-stop; robot 1, room 1)

1. **How hard a cancelled vendor drive brakes** (the decisive unknown): normal_navi across the open middle of the
   room at its 0.7 m/s, our cancel_task sent at a taped line (scripts/nav_robot.py's drive with a cancel at a set
   distance, the pose log at 10 Hz + the watch recording). Three runs; also one pause_task. Read the roll distance and
   fit `d = v·LAT + v²/(2A)`: A and LAT. Bench assumptions: A 0.5 m/s², LAT 0.15 s. If A ≥ 1.0 the latency band can
   come down again (`watch.CMD_LATENCY`) and contacts fall to the §4 A/B level.
2. Does a cancelled normal_navi roll **straight on, or along its curve**? (Same runs, one on a curving route past the
   table at ~0.6 m: watch the pose's yaw after the cancel.) The fake rolls straight.
3. go_to table / shelf / conveyor with the defaults (the latency band): note where the watch cancels (the band is
   0.785 m at 0.7 m/s now) and whether that ends `blocked` more often than before near the stand spots.
4. **The smart mode's side envelope** (VENDOR_SIDE, a guess of 0.15 m): drive_path at 0.2 m/s past a box at 0.45 /
   0.50 / 0.55 m from the base's centre line; log where the vendor holds or slows.
5. The tight squeeze through room 1's door or two boxes 0.80 m apart (`ROPLAY_NAV_TIGHT=1`): it should stay plain
   until through when the vendor's stall started it.
6. **The 0.87 m flat top** in map 4 at x 0.71-1.36: table or conveyor? Measure it and fix simbench_room1.TABLE /
   room1_twin.TABLE (`confirmed`).
7. `ROPLAY_PLACE_WORDS=1`: "take me to the assembly line" goes to the conveyor; with two tables taught, "go to the
   table" asks which.

## 9. nav-follow3: why follow scored 0 of 12 (12-18 night)

Branch `nav-follow3` (from g2-runtime 5c044b22, the nav-goto2 merge). Not merged, not pushed. Full runs on the NVIDIA
Spark (`--full --proc 8 --procthor 8 --tasks follow,giveway --workers 4`, twice or three times each, plus one
default-size `--full` = 12 + 12 rooms); single seeds replayed with the driver's tick log on the Mac and the Spark;
`scripts/nav_scorecard.py` on the Mac.

**Short answer.** Mostly the bench. The follow walker's route put waypoints where the robot stood (5 of the 12 rooms
had one within 1 m of home; proc 7's first was 0.11 m from it) and legs back through the follower. The walker could
never reach a waypoint the robot stood on, so it circled the robot at 0.75-0.80 m, centre to centre (it walked 22.8 m
in 45 s in 7 of 12 runs while the robot moved 0.2 m). A person that close is inside follow's give-way distance, so the
robot sat in `giving way` -- by design -- for 77 % of the ticks, held by `trail` (nothing driven behind it to back
along), turning on the spot to keep facing them. With a walker that leads, follow passes 4-6 of 11 rooms with 0-1
robot-caused contacts. Two robot-side findings came out of the replays (§9.3): one fixed (a give-way reverse into a
person beside or behind), one left (low-box run-overs while following in clutter).

### 9.1 Contacts by cause (bench change)

The Monitor now labels every contact event (`simbench_world.Monitor._walker_cause`):
- **robot**: anything static (furniture, wall, low box, a standing person); with the walker, the base's own motion over
  the last 0.25 s closed the gap by more than 5 mm (the walker held where they are now). A turn on the spot that
  swings a corner into them counts as the robot's.
- **walker**: the walker stepped into a base that stood or moved away.
- A walker contact that the base then pressed on into is re-labelled the robot's (`[walker->robot]`).

`contacts` stays the total; rows and summaries add `contacts_robot` and `contacts_walker`. Follow and give-way score
only `contacts_robot` as a failure (goto, doorway and explore_go have no walker: their two counts are equal).

The old walker (`ROPLAY_BENCH_WALKER2=0`), 8 + 8 rooms, 12 follow runs. Every contact was with the walker (none with
furniture or boxes):

| run | contacts | robot-caused | walker-caused |
|---|---|---|---|
| Mac, 428e5d3d (`follow3_before_classified.json`) | 18 | 10 | 8 |
| Spark a (`follow3_f_old_a.json`) | 17 | 4 | 13 |
| Spark b (`follow3_f_old_b.json`) | 17 | 5 | 12 |
| Spark, 12 + 12 rooms, 17 runs (`follow3_f12_old.json`) | 33 | 15 | 18 |

The robot-caused ones are the base turning on the spot (giving way, keeping the circling walker in view), or backing
away from them, with the walker at 0.75-0.80 m: the base's corners sweep 0.52 m and the bench's torso box reaches
0.22 m from its centre, so neither move had room. The walker-caused ones are the walker's step rule: KEEP was 0.75 m
centre to centre, measured from their left leg, which let a torso meet a corner of a base that stood still.

**The walker no longer walks into a robot** (`Walker.WALK2`, default; `ROPLAY_BENCH_WALKER2=0` = the walker before):
- a step never takes their body nearer the base's footprint (turned to its heading) than WALK_CLEAR = 0.25 m (above
  follow's 0.20 m person-gap bar, so a pass the walker chose can't fail the robot); blocked, they step aside (their
  right first, up to 90°), else wait;
- a pass aims 0.5 m past the robot's centre. The spot right beside it was a fixed point: once the walker stood on it,
  the robot was still "ahead" by a hair, and they stood there for good (proc 2);
- a person's (x, y) is their body's centre (it was the left leg, 9 cm off the torso).

With the new walker: 0 walker-caused contacts in every run (follow and give-way).

### 9.2 Why `following` was 1-2 %

Checked one by one, on replays of proc 7, proc 2, proc 5, proc 6, procthor 1, procthor 14 with the tick log:

| suspect | finding |
|---|---|
| tracker enrolment / detection on bench people | **not it.** The bench doesn't render people for a detector: `PersonFeed` hands follow the walker's true position, 0.1 s old, dropped at the robot's measured miss rates by range (smooth_twin), plus the LiDAR torso clump. A detection was folded in on 96-100 % of the ticks; `searching` 0 % in 11 of 12 runs |
| the holds (named throttles) | `trail` 3487 of ~4900 ticks (old walker, `f_old_a`): giving way with no driven trail behind to back along, so the reverse is refused. Next: `taper` 94, `ramp` 86, `detour` 43, `turn` 27 |
| the state | `giving way` 77 % of ticks (`f_old_a` 0.765, `f_old_b` 0.772): the walker inside GIVE_WAY_NEAR (1.0 m) |
| the floor watch | no `gaze` throttle or floor hold in the old-walker runs |
| the person exclusion (turn guard) | not the cause of the low share; it is where the old walker's robot-caused contacts came from (§9.3, 4) |
| **the walker's route** | **the cause.** Waypoints within 1 m of home in 5 of 12 rooms (0.11 m in proc 7, 0.21 m in procthor 1), legs back through the robot: the walker circled the robot at 0.75-0.80 m trying to reach a spot it stood on |

The 97 % from the recorded runs is a different number: the card's `following_open` is "following" among the ticks
where the person is beyond PED_RESUME (1.5 m) and the robot isn't giving way. The bench's `following` is over every
tick. Follow rows now carry the card's numbers too (`nav_card.tick_metrics`: `following_open`, `open_ticks`,
`cmd_desire_open`, `held_ticks`, `turn_holds`, `obstacle_holds`) and `giving_way`. On the old walker, `following_open`
was already 0.99-1.00: whenever the person was 1.5 m+ off, the robot followed.

**Bench fixes to the follow task** (scripts/nav_simbench.py):
- the route keeps waypoints 1.5 m off home (AVOID_R) and no leg passes within 1 m (PASS_R) of where the follower may be
  (home for the first leg, then 0.8-3 m back along the walk). A room too small for that allows the pass, then
  waypoints down to 1.0 m;
- a leader skips a waypoint within 1.0 m of the robot (Walker.LEAD_SKIP);
- a room with no leader walk at all (procthor 13: none of 1.5 m+ that doesn't end at the robot) is `skipped`. So follow
  ran 11 rooms, not 12;
- a follow that ended `failed` (lost them, a robot error) is no success. Before, a run lost on its second tick had
  `following` 1 of 2 ticks = 0.5, and passed;
- the first depth render happens before the drive. On a loaded EGL host it took seconds, which is 4× that in sim: the
  follow's second tick came 5 sim s after its first, and it lost them at once (seen on the Spark with 3 replays at a
  time, not in the scorecard runs).

### 9.3 Robot-side findings

1. **Fixed: giving way backed into a person beside or behind it** (follow.py, `GIVE_WAY_FACE_ON`, default on;
   `ROPLAY_FOLLOW_GIVEWAY_FACE=0` = before). The give-way branch reverses whatever the person's bearing, and the driver
   backs straight (nav-overnight's rule against arcs). In `--one follow procthor 7` (procthor 14) the walker passed the
   robot's side: it backed at 0.15 m/s with them at 105° → 175°, the gap went 0.92 → 0.73 m, and it came within 0.17 m
   of their body. The rear watch let it through: its band at 0.15 m/s is ~0.1 m. Now, past GIVE_WAY_BEARING (60° off
   the nose) there is no reverse. It turns to face them (the holding turn, which the turn guard allows or holds) and
   backs off once they are ahead.

   This is strictly safer: it only ever swaps a reverse command for zero, plus the turn the holding state already
   makes. So it is on by default. Effect (8 + 8 rooms): person-gap failures 2 per run → 0.67 per run; least person gap
   0.146 / 0.161 → 0.194 / 0.208 / 0.196 m; `trail` holds 328 / 261 → 141 / 144 / 139 ticks (fewer refused reverses);
   success the same.
2. **Left: low-box run-overs while following in clutter.** 0-4 robot-caused contacts per 11 follow runs, all with low
   boxes (6-12 cm). They happen in proc 7, procthor 14 and proc 4, as the base turns toward the person or steps round
   something. One case: `--one follow proc 7`, a 6 cm box at the front-left corner during a 0.5 rad/s turn. A box
   under 10 cm is seen only by the floor watch, and in the bench the floor watch's frame always looks straight ahead
   (yaw 0 at the drive pitch), not where the corner sweeps. On the robot the head looks at the person, so the bench
   is the kind case. This is §4's failure mode 3, still open. It needs the turn guard to hold turns over floor not
   seen lately (a "floor-fresh" sweep check), or the gaze to glance at the sweep before a turn (nav-gaze's lane). Not
   attempted here.
3. **Tried, left off: `ROPLAY_FOLLOW_HOLD_LAPSE=1`.** After a vendor stall, follow waits until the person is 0.2 m
   further than at the hold (nav-follow2, for the vendor holding *for the person* at 1.4-1.6 m). Twice (proc 5,
   procthor 14) the stall came while stepping round something with the person ~2.9 m off, and the leader waited at
   3 m: both stood for 37 s. The flag lets that bar lapse after 3 s when the person was 2 m+ off. Bench: 0.364 /
   0.364 success with 2 + 2 low-box run-overs, against 0.364 / 0.545 with 0 for the defaults. No gain, more
   pushing near clutter. Default off. The real deadlock (the robot never re-tries while the person waits) is still
   worth a look on the robot.
4. **Noted: the turn guard's person exclusion.** PERSON_CLEAR_M = 0.80 leaves the followed person's points out of
   the turn guard once their *track* is 0.80 m+ from base_link. A corner sweeps 0.52 m; with the bench's box torso
   (0.22 m to its corner) and a lagging track, the margin is a few cm. That was where the old walker's robot-caused
   contacts came from: a person circling at 0.75-0.80 m. No change: no real person circles that close, and with the
   new walker it never happened.

### 9.4 Before → after (Spark; 8 + 8 rooms unless marked)

before = this branch with `ROPLAY_BENCH_WALKER2=0` (the old walker, the old routes; contacts classified); after
(bench) = the new walker and routes, robot code as g2-runtime; after (bench + face) = plus the give-way fix (the
branch's defaults).

| task | run | ran | success | contacts (robot / walker) | box run-overs | least person gap | following (all ticks) | following_open | giving way | path_ratio | end_gap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| follow | before a / b | 12 | **0.0 / 0.0** | 17 (4 / 13) / 17 (5 / 12) | 0 | -0.045 / -0.038 | 0.11 | 0.99-1.00 | 0.77 | 0.01 | 0.96-1.09 |
| follow | after (bench) a / b | 11 | 0.364 / 0.545 | 0 / 0 | 0 | 0.146 / 0.161 | 0.46-0.47 | 0.88-0.89 | 0.19-0.21 | 0.30 | 1.65-1.66 |
| follow | **after (bench + face) a / b / c** | 11 | **0.455 / 0.545 / 0.364** | 0 / 0 / 1 (1 / 0) | 0 / 0 / 1 | 0.194 / 0.208 / 0.196 | 0.43-0.47 | 0.81-0.87 | 0.19 | 0.23-0.24 | 1.68-1.88 |
| follow | `HOLD_LAPSE=1` a / b (no face) | 11 | 0.364 / 0.364 | 2 (2 / 0) / 2 (2 / 0) | 2 / 2 | 0.201 / 0.156 | 0.47-0.49 | 0.88 | 0.20 | 0.22-0.31 | 1.62-1.71 |
| follow, 12 + 12 | before | 17 | 0.0 | 33 (15 / 18) | 0 | -0.040 | 0.13 | 0.92 | 0.69 | 0.02 | 1.13 |
| follow, 12 + 12 | after (bench) / (bench + face) | 16 | 0.50 / 0.50 | 1 (1 / 0) / 1 (1 / 0) | 1 / 1 | 0.168 / 0.176 | 0.53 / 0.49 | 0.92 / 0.86 | 0.17 / 0.16 | 0.28 / 0.25 | 1.58 / 1.70 |
| giveway | before a / b | 5 | 0.8 / 0.8 | 0 | 0 | 0.109 / 0.130 | | | | | |
| giveway | after, every run (5 runs) | 5 | **1.0** | 0 | 0 | 0.25 | | | | | |
| giveway, 12 + 12 | before → after | 8 | 0.75 → 1.0 | 0 | 0 | 0.072 → 0.25 | | | | | |

Files: `results/nav_simbench/follow3_f_old_{a,b}.json`, `follow3_f_def_{a,b}.json`, `follow3_g_face_{a,b,c}.json`,
`follow3_f_lapse_{a,b}.json`, `follow3_f12_old.json`, `follow3_f12_def.json`, `follow3_g12_face.json`,
`follow3_before_classified.json` (the Mac).

Reading it:
- **follow 0 → ~0.45** (mean of 5 runs at 11 rooms; a run moves 0.36-0.55, one room is 0.09). 12 + 12: 0 → 0.50. The
  gain is the bench: a walker that leads. `path_ratio` 0.01 → 0.24-0.30: the robot now drives after them.
- **What still fails follow** (after, 33 runs): mostly `following` < 0.5 over all ticks, in the 2-3 rooms where the
  leader walks back near the robot (giving way, 16-21 % of ticks) and in cluttered ones (detour, `hold gap`, vendor
  stalls). `following_open` stays at 0.81-0.92. The bar (0.5 over every tick) is unchanged.
- **giveway 0.8 → 1.0** is the walker. Before, the polite walker stepped within 0.11-0.13 m of the base (the 0.15 m
  bar), walker-caused. The robot now yields less (`yield_share` 0.67-0.72 → 0.52-0.57) because the walker passes wider.
- Run-to-run noise at 11 follow rooms is about ±0.1 (one room = 0.09); contacts 0-4. Differences below that are noise.

### 9.5 The second gate: scripts/nav_scorecard.py (recorded robot runs + twins)

Against `results/nav_scorecard/goto2_default.json` (the g2-runtime card). The FAILs it shows are the baseline's own:
cmd/desire 0.79, turn holds 20, a track jump, track_off 0.085, give-way settle 0.95 m, room1 on map 4.

| card | what ran | real (10 recorded runs) | smooth twin | room1 / replan | gate |
|---|---|---|---|---|---|
| `follow3_default.json` | bench changes only (follow.py flags off; before the face fix) | every metric equal to the baseline (following_open 0.968, searching 0.025, turn holds 20, ...) | equal or within noise (steer_revs 1.060, closest_robot 1.229) | equal (16/24, 6/8, 6/8; 29/52, 0 contacts) | **PASS** |
| `follow3_holdlapse.json` | `ROPLAY_FOLLOW_HOLD_LAPSE=1` | equal | 1.095 / 1.217 | (merged) | **PASS** |
| `follow3_face_full.json` | the branch's defaults (give-way face on) | **every metric equal** | first run: steer_revs_s 1.048 → 1.137 and closest_robot 1.226 → 1.203 marked WORSE (bar ≥ 1.15 still met) | replan 29/52, 0 contacts | FAIL (those two) |
| `follow3_face_rerun.json` | the same defaults, smooth again | (merged) | steer_revs_s 1.050, closest_robot 1.214 | (merged) | **PASS** |

The face run's two WORSE marks are noise:
- `steer_revs_s` moved most in drive_path scenes that follow.py never runs: doorway 4.05 / 1.01 / 2.37 and door76_around
  0.60 / 0.59 / 1.85 across the three cards.
- `closest_robot` came from person_behind_close (1.253 → 1.203). The same scene, 4 seeds each on the Spark, face on vs
  off: closest_robot mean 1.245 vs 1.247 (least 1.207 vs 1.220), steer_revs_s mean 1.00 vs 1.14.
- The smooth section rerun passes.

Every recorded-run metric is unchanged with the face fix.

### 9.6 Files and tests

- `roplay/runtime/navigation/simbench_world.py`: Monitor contact causes (`contacts_robot`, `contacts_walker`,
  `_walker_cause`, `CAUSE_WIN`, `CAUSE_EPS`), `body_clear`, Walker WALK2 (WALK_CLEAR, LEAD_SKIP, PASS_BEYOND, SIDESTEP),
  people centred, the first depth render up front.
- `scripts/nav_simbench.py`: success on robot-caused contacts only (follow, giveway), follow `failed` is no success,
  the follow route (`_walker_route(avoid=)`, AVOID_R, PASS_R, FOLLOW_BACK), the card's numbers on follow rows, the
  summary columns.
- `roplay/runtime/navigation/follow.py`: GIVE_WAY_FACE_ON / GIVE_WAY_BEARING (on), HOLD_LAPSE_ON / VENDOR_PERSON_M /
  VENDOR_LAPSE_S (off).
- `tests/test_nav_follow3.py` (11 tests): the walker passes a standing robot at any heading without touching it, a
  leader skips a waypoint at the robot, the contact cause, the routes lead away, the hold lapse, the give-way face.
  With `tests/test_nav_follow2.py`, `test_follow_head.py`, `test_nav_simbench.py`, `test_nav_smooth.py` and
  `test_nav_goto2.py`: 81 passed on the Mac (final commit).
- Not touched: safety.py, motion_gate.py, rehearsed.py, orchestrator/tools.py, sim/skills.py, real_g2.py,
  table_live.py, brain.py, home.py, real_nav.py, vendor config, speed caps.

### 9.7 For the robot (supervised; nothing here needs a robot run first)

1. Give-way face: someone walks past the robot's side within ~0.9 m while it follows. It should turn to face them,
   not back straight toward them. In the tick log, `cmd` vx < 0 should appear (state "giving way") only with the
   person within 60° of the nose.
2. Follow in a cluttered spot with a low (5-10 cm) box near the path: does a turn toward the person sweep a corner
   over it? (The bench's open failure; on the robot the head is on the person, not the floor.)
3. The hold after a vendor stall with the person ~3 m off and waiting: does it ever drive again? (Bench: never.)

## 10. nav-lowbox: never run over a low box (12-18)

User, 12-18: *"I don't want to run over a box."* Branch `nav-lowbox` (from g2-runtime 944187b4, the nav-follow3 merge).
Not merged, not pushed. Bench runs on the NVIDIA Spark (`--full --proc 8 --procthor 8 --tasks follow,giveway,goto
--workers 3`, two at a time, 11 follow / 5 give-way / 57 goto rows each); `scripts/nav_scorecard.py` and
`scripts/floor_scorecard.py` on the Mac.

**Short answer.** The bench was the kind case (§9.3 2). Driven by the real gaze head, the run-overs rise to 19 in 77
follow runs (0-7 per 11). They are the *rear* corners, and sometimes the front ones, swinging over a box as the base
turns on the spot. That floor is beside or behind the base, where no head pose can see it. The fix, behind
`ROPLAY_NAV_SEEN_SWEEP=1`: before a turn or an arc is sent, the floor its footprint will sweep must have evidence
(seen in two floor-watch frames lately, seen clear in the last 20 s, or covered by the base itself). Otherwise the
turn slows to the part that has evidence, or waits while the head glances there. Result: **0 run-overs** in every
flag-on run, with follow success and following share up. The cost is head-down time and the longest start hold
(§10.5).

### 10.1 Step 1: the honest bench

`simbench_world.Rig` now runs nav_gaze on the bench's driver exactly as `nav_gaze.attach` does on the robot (where
`ROPLAY_NAV_GAZE=1` is set). That means the intent scheduler, the gaze speed cap and start gate, the floor watch's
memory replaced where it saw the floor, the look up before enrol, and LiDAR-alone tracking through a glance.

- **The head (`BenchHead`).** It moves at the maker's 0.66 rad/s and 3.4 rad/s² on nav_gaze's min-jerk path, within
  its pan and pitch limits. The joints reach the command `floor_watch.HEAD_LAG_S` (0.14 s) late.
- **The floor frames.** Each depth frame is rendered where that lagged head looks, and lifted at the same pose (the
  robot lifts with the joints at exposure). Before this, every frame was rendered at yaw 0 and the drive pitch.
- **The scheduler's clock.** The gaze thread runs on the sim clock.
- `ROPLAY_BENCH_GAZE=0` gives the old bench.
- **The person.** Still handed over at the robot's measured miss rates whatever the head's yaw (unchanged; a caveat
  below).

Rows now carry `head_down` (the share of the gaze's ticks spent in a floor look: the 12-17 complaint),
`floor_looks`, `gaze_start_max_s` / `gaze_start_total_s` (nav_card: a start held still for a floor look),
`sweep_wait_ticks`, and, on every contact, where on the footprint and in what motion it came (`fp(x, y) v= w=`).

### 10.2 Where the run-overs are

Here are the 14 robot-caused low-box contacts of the five flag-off runs that carry the contact point (v2_base a/b/c,
v4_base_d, v4_base_12; seeds proc 4, 5, 7 and procthor 7):

| motion at contact | contacts | footprint point |
|---|---|---|
| turn on the spot (v 0, \|w\| 0.35-0.5) | 9 | front corners 4 (fp(+0.40, ±0.33)), rear corners 5 (fp(-0.39, ±0.33), fp(-0.31, ±0.33)) |
| arc (v 0.05-0.23, w -0.45) | 2 | rear-left side (-0.31, +0.33); front-right side (+0.17, -0.33) |
| straight on after the arc's contact (same event chain) | 2 | right side (+0.13 / +0.07, -0.33) |
| reversing along the trail after a spin met the box | 1 | rear edge (-0.39, -0.05) |

Two things follow from this:
- **The rear corners can't be glanced at.** From the base's own pose, no head pose sees the floor beside or behind
  it. The view's near edge is ~0.37 m ahead even at the head's lowest pitch (0.4712), and the floor watch keeps only
  points ahead of base_link. So evidence for that floor can only be older: frames from when it lay ahead, or the
  base's own footprint.
- **The front corners and the arcs' sides can be glanced at**, if the head goes there before the turn.

### 10.3 Step 2: no turn over floor without evidence (`ROPLAY_NAV_SEEN_SWEEP=1`, off by default)

Code: `roplay/runtime/navigation/seen_sweep.py` (the module doc is the full argument), hooked into
`real_nav._sweep_hold`. It is called by every velocity loop (`_follow_smart`, `_drive_smart`, the replan loop). It
needs `ROPLAY_NAV_GAZE=1` (the robot's setting) and attaches in `nav_gaze.attach`.

**The check.** Each tick with a turn in the twist (|w| > 0.05 rad/s):
1. Take the area the footprint (+2 cm) sweeps over the next 0.8 s (`turn_guard.SWEEP_S`), less the footprint now and
   the straight strip ahead (still the gaze corridor's). The twists already sent but not yet at the wheels
   (`smooth.LAT_CMD` + a tick) are rolled out first.
2. Every swept point needs evidence:
   - **seen**: in two frames the floor watch itself folded into its memory within 4.5 s, so anything low there is in
     the memory, confirmed, and the turn guard refuses the turn if it would touch it;
   - **seen clear**: the floor watch's own levelled frame showed floor there, with nothing in the band in or next to
     the cell, within `SEEN_CLEAR_S` 20 s (GUESS), and nothing in the band seen there since;
   - **driven**: the point lay under the footprint at one of the poses of the last 60 s (`backing.TRAIL_AGE_S`,
     the trail's own age; an exact test on the kept poses, so a second turn on the same spot isn't held by the cells
     on the edge of the first).
3. A cell without evidence counts only as part of a 2 x 2 block (10 cm) of such cells. A thing that size touching a
   cell with evidence has points in that cell.

**What happens when the check fails:**
- The fastest part of the turn (½, ¼) whose sweep has evidence goes. The base turns as far as the floor is known,
  more slowly, and the head doesn't move.
- If none does, the turn waits (w = 0; an arc goes straight, since the forward strip is the corridor's). If every
  unseen cell is one a head pose can see, the gaze glances there: `GazeScheduler.request_sweep`, the head straight to
  the cells' middle, down to the joint limit 0.4712 if the nearest needs it. The glance ends the tick the turn stops
  asking (the frames say when it's done, not a dwell). That is the intent gaze's "glance where it will move".
- If some unseen cell is one no head pose can see (`sweep blind`), there is no glance (it would be a look down for
  nothing). The turn is held as the turn guard holds one, with the same way out: past `TURN_STUCK_S`, follow backs
  out along its trail.
- A glance that hasn't given its cells evidence within 3 s from about the same pose stops: those cells then count as
  blind.

**The start (GUESS, said as one).** A motion loop begins where the base can turn on the spot. It drove there, or a
person placed it (the bench keeps boxes 0.95 m+ off home). So the start pose's turn circle (0.62 m) counts as
driven, except cells a frame saw something in the band in during the last 60 s. Without this, a robot that stood
still for more than 20 s could never turn: the floor beside and behind it is in no head pose's view.

**Also under the flag:**
- The floor watch folds in its newest frame at 10 Hz while the base stands or turns (before, only while it drove
  forward). The floor the head sees while it watches the person becomes evidence for a later turn.

**In every mode (inert without the flag):**
- `FloorWatch.on_view` hands each trusted frame to `FloorFresh.mark_clear`.
- Each contact in the bench says where on the footprint it came.

### 10.4 Before → after (Spark; mean over runs, range in brackets)

The final flag-on code is `b918e260`. Flag off is behaviour-identical to g2-runtime: `_sweep_hold` returns at once
without the flag, and the gaze's sweep look never starts.

**follow, 8 + 8 rooms (11 follow rooms a run):**

| bench, code | runs | success | low-box run-overs (robot-caused) | following | following_open | cmd/desire open | least person gap | path_ratio |
|---|---|---|---|---|---|---|---|---|
| old bench (head fixed straight ahead), g2-runtime | 2 | 0.364 | 2 (1 / 1) | 0.444 | 0.834 | 0.808 | 0.204 | 0.250 |
| honest bench, flag off, first 4 runs (¹) | 4 | 0.364 (0.18-0.55) | 9 (2 / 1 / 6 / 0) | 0.466 | 0.837 | 0.686 | 0.200 | 0.219 |
| **honest bench, flag off** | 4 | 0.409 (0.36-0.45) | **12** (1 / 7 / 2 / 2) | 0.466 | 0.835 | 0.688 (0.66-0.71) | 0.198 | 0.218 |
| **honest bench, `ROPLAY_NAV_SEEN_SWEEP=1`** | 3 | **0.576** (0.45-0.64) | **0** (0 / 0 / 0) | **0.561** | 0.843 | 0.649 (0.61-0.69) | **0.248** | 0.288 |

**follow, 12 + 12 rooms (16 follow rooms a run):**

| | runs | success | run-overs | following | following_open | cmd/desire open | least person gap |
|---|---|---|---|---|---|---|---|
| flag off | 3 | 0.500 | **8** (2 / 4 / 2) | 0.508 | 0.879 | 0.693 | 0.204 |
| flag on | 2 | 0.562 | **0** (0 / 0) | 0.552 | 0.866 | 0.649 (0.59-0.70) | 0.209 |

**giveway** (5 or 8 rooms a run): 1.000 success, 0 contacts in every run, on and off.

(¹) These four ran before the fix for `BenchHead` returning NaN for the first 0.14 s after its first command. They
are kept for the run-over count only.

The honest baseline has 29 robot-caused low-box run-overs in 136 follow runs (0-7 per run). The flag-on code had
none in its 5 final runs (65 follow runs). Over every flag-on version this branch ran, there were 289 follow runs and
one run-over: v4, 12 + 12, `proc 7`, fp(+0.31, -0.33) at w -0.12. That was a turn slowed to a quarter while the
faster twist still in flight turned it on. Since then the check rolls the in-flight twists out first, where they turn
faster than the turn checked.

**goto** is not changed by the flag. Its run-overs and contacts come at the vendor's own turns (normal_navi spinning at
±1.0 rad/s, or arcing at 0.3 m/s), at the same seeds with the flag on and off (procthor 1 table, proc 0 / procthor 3
shelf, proc 3 conveyor):
- low-box run-overs: flag off 4 in 8 runs (all in one run), flag on 2 in the 3 final runs;
- furniture contacts at a vendor spin: ~1.5 a run either way;
- success 0.382 / 0.374.
This is §4 failure mode 1's family, and it stays open (§10.7).

### 10.5 What it costs

| (follow, 8 + 8) | flag off (4 runs) | flag on (3 runs) | 12 + 12 off / on |
|---|---|---|---|
| head down (the gaze's ticks in a floor look) | 0.188 (0.18-0.19) | **0.227** (0.22-0.24) | 0.180 / 0.211 |
| floor looks per run | 5.9 | 7.2 | 5.3 / 5.7 |
| start hold, longest | 1.41 s | **1.70 s** (1.44-2.14) | 1.36 / **2.57 s** |
| start hold, total per run | 1.59 s | 1.07 s | 1.32 / 1.01 s |
| cmd vs desire, open | 0.688 | 0.649 | 0.693 / 0.649 |
| following (every tick) / following_open | 0.466 / 0.835 | 0.561 / 0.843 | 0.508 / 0.879 → 0.552 / 0.866 |
| turn waiting for a glance (`sweep`) | - | 9 ticks a run (~0.45 s) | |
| turn held for floor no head pose sees (`sweep blind`, named first) | - | 121 ticks a run | |
| backing out along the trail | - | 15 ticks a run | |
| follow ended "lost" | 0 of 44 | 2 of 33 | |

Head down was 0.20 → 0.35 in the first versions. The glance held a dwell of its own after the turn had its frames,
and looked even when floor no head pose sees was also in the way. Those two fixes brought it to 0.23: +4 points on
the intent gaze's 18-19 %.

The longest start hold rises: a turn at the start that waits for its glance. But the total held per run falls,
because a slower part of the turn goes instead of the whole one waiting.

`sweep blind` is the price of the rear corners. A turn that would swing them over floor nobody has seen goes
straight, if it is an arc, or holds. Mostly the robot drives on and turns once the floor is known.

### 10.6 The gate

| gate | result |
|---|---|
| low-box run-overs, honest bench, flag on | **follow and give-way: 0** in every final run (8 + 8 three times, 12 + 12 twice), on the Spark. goto: 0-1 a run, the vendor's own turns, not changed by the flag (§10.4) |
| `scripts/nav_scorecard.py` (flag on) vs `follow3_face_full.json` (the g2-runtime card) | **PASS**, `results/nav_scorecard/lowbox_sweep_v7.json` |
| `scripts/floor_scorecard.py compare` real / sim vs `real_after` / `sim_after` | **nothing worse**: identical numbers. The floor watch's output doesn't change; only the `on_view` hook was added (`results/nav_floor/real_lowbox.json`, `sim_lowbox.json`) |
| behind a flag unless every row is equal or better | not every row is (head down, the longest start hold, cmd/desire): **`ROPLAY_NAV_SEEN_SWEEP=1`, default off** |

The nav scorecard, row by row:
- **Real (the 10 recorded runs, flag on):** following_open 0.968 → 0.968; cmd/desire 0.787 → 0.791; spin 0.029 →
  0.013; swivels 39 → 12; turn holds (clear) 20 → 10, cable 38 → 8; searching 0.025 → 0.025; phantom holds 0 → 0.
  Every other row is the same. The longest gaze start hold is 2.313 s, as before.
- **Twins:** within noise. smooth closest_robot 1.203 → 1.224; steer_revs 1.137 → 1.098; room1 t2 6/8 → 7/8, t3
  6/8 → 5/8 (the room1 seeds swing like that between runs; not marked worse); replan 29/52 and 0 contacts. The
  twins run no gaze head, so the flag can't act there: they show only that nothing else moved.
- **Two caveats.**
  - The real replay is open loop. A glance asked for can't add a frame (the head looked where it looked that day).
  - Sweep holds are named `sweep` / `sweep blind`, not `turn`, so `turn_holds` can't show them. cmd/desire does.
- **An intermediate version failed this gate.** v6 rolled the in-flight twists out for every turn. In the replay,
  clear_r1b's searching went 0.084 → 0.231, with 6 phantom holds. Rolling them out only where they turn faster than
  the turn checked (the slowed-turn case that caused the run-over) put it back.

Bench noise at 11 follow rooms is about ±0.1 success (§9.4). The success and following gains are at the edge of it.
The run-overs (12 → 0 and 8 → 0) and head down (+0.04, both sides' ranges apart) are not.

### 10.7 Not covered, and findings

- **goto's normal_navi turns.** The vendor spins on the spot (1.0 rad/s) when a navigation starts or replans, and
  arcs at 0.3-0.7 m/s. Neither its planner nor its check sees a box under 10 cm. Our watch judges only the straight
  strip, and the seen-sweep check runs only in our own velocity loops. To cover it: turn the base ourselves (velocity
  mode, the check on) to the path's first heading before handing the goal over, plus §4's cancel-brake measurement.
  Not done.
- **The start circle is a guess.** At a motion loop's start the base's own turn circle counts as driven. On the
  robot, the robot test below checks it.
- **Seen-clear lifetime: 20 s (GUESS).** Nothing re-measures it.
- **The other turns are not covered.** The look-around's 360° (at home), dock, the final approach's squaring, and
  reversing all stay the turn guard's and the trail's.
- **The bench's person** is still handed to follow whatever the head's yaw. A floor glance does cost the real robot
  detections. The tracker's LiDAR-alone coast covers it, but the bench doesn't charge for it.
- **Finding, not changed (nav_gaze, the intent policy).** In `GazeScheduler.step`, the `else:` after
  `if self.mode in (UP, FREE)` sets an ongoing floor look's target to `(ahead, PITCH_FLOOR)`. So after its first tick,
  every intent floor look goes to the drive pitch straight down the way: the shallow, person-leaning look that
  `_floor_target` plans is overwritten. The sweep glance is exempt (`elif not self.sweep_look`). Worth a look in
  nav-gaze's lane: it may be part of why looks "deepen".

### 10.8 Files and tests

- `roplay/runtime/navigation/seen_sweep.py` (new): the check, the start circle, the glance give-up, `attach`.
- `roplay/runtime/navigation/real_nav.py`:
  - `seen_sweep` / `_sweep_w` on the driver;
  - `_sweep_hold`, `_in_flight`, `_sweep_w_now`, hooked in `_follow_smart`, `_drive_smart` and the replan loop;
  - a `sweep blind` hold takes follow's turn-stuck way out;
  - all inert without the flag.
- `roplay/runtime/navigation/nav_gaze.py`:
  - `GazeScheduler.request_sweep` and the sweep look (down to the joint limit for that look only);
  - `FloorFresh.mark_clear` / `clear` / `occ` / `fw_seen`;
  - `attach` calls `seen_sweep.attach`;
  - the summary carries `sweep_looks` and `seen_sweep`.
- `roplay/runtime/navigation/floor_watch.py`: `FloorWatch.on_view` (once per new trusted frame; None by default).
- `roplay/runtime/navigation/follow_shadow.py`: attaches the check under the flag, as on the robot.
- `roplay/runtime/navigation/simbench_world.py`: `BenchHead`, the gaze on the bench's driver (`Knobs.gaze`,
  `ROPLAY_BENCH_GAZE=0` old), frames rendered at the head's yaw and pitch, the contact point and motion.
- `scripts/nav_simbench.py`: `_gaze_mark` / `_gaze_cols` (head_down, floor looks, the start gate, sweep waits) on
  follow, give-way and goto rows and in the summary.
- `tests/test_nav_lowbox.py` (13 tests):
  - the swept area (rear corners in, the strip out);
  - each kind of evidence, and seen-in-a-cell cancelling seen clear;
  - the single-gap-cell rule and the start circle;
  - the glance request and its end, and the give-up;
  - `on_view` once a frame, two frames for seen;
  - the flag off;
  - `BenchHead`'s lag;
  - the in-flight roll-out.
  With `test_nav_gaze.py`, `test_nav_floor_speed_looks.py`, `test_nav_simbench.py`, `test_nav_follow3.py`: all pass
  on the Mac.
- Not touched: safety.py, motion_gate.py, rehearsed.py, orchestrator/tools.py, sim/skills.py, real_g2.py,
  table_live.py, brain.py, home.py, the vendor config, speed caps, any safety or test bar.
- Results:
  - `results/nav_simbench/lowbox_{old_a,old_b, honest_0a..0d, honest_a..d, honest_12a..c, sweep_a..c, sweep_12a,12b}.json`;
  - `results/nav_scorecard/lowbox_sweep.json` (all sections) and `lowbox_sweep_v7.json` (the real section on the
    final code, merged);
  - `results/nav_floor/{real,sim}_lowbox.json`.

### 10.9 Robot test, 5 minutes (supervised, someone at the e-stop; robot 1; nothing here needs it first)

Setup: a low box (6-10 cm tall, a shoebox lid on a book will do). Stand 2 m ahead of the robot.

    ROPLAY_NAV_GAZE=1 ROPLAY_NAV_SEEN_SWEEP=1 python scripts/nav_robot.py follow --secs 90

1. **The start circle (1 min).** Put the box 25-30 cm off the robot's rear-right corner before saying "follow me".
   Walk to its left (~70°) so it must turn left on the spot: the rear-right corner swings toward the box.
   - *Expected:* the box is inside the start circle and in no frame, so the turn goes. This is the GUESS: watch that
     corner, e-stop if it closes in.
   - *The point:* record whether the corner passes clear of the box. This is the case the start circle can't see.
2. **The rear corner mid-follow (2 min).** Lead the robot 2-3 m straight (it drives past the box at ~20 cm on its
   right). Then step to its left so it turns on the spot.
   - *Expected:* `held: sweep blind` in the tick log, and no turn while the rear-right corner would swing over the
     box. It goes straight on or backs out along its trail, then turns.
   - *Fail:* any contact. Send `summary.json`.
3. **A front corner (1 min).** Box ~0.5 m ahead-left of the front-left corner, never in view (you stand right). Step
   left.
   - *Expected:* the head glances down-left (`gaze.sweep_looks` ≥ 1, `held: sweep` for ~0.5 s), then the turn either
     goes (the box isn't on the sweep) or is refused by the turn guard (it is).
4. **The cost (1 min).** Walk an open L.
   - *Expected:* head down ≤ ~25 % (the summary's floor ticks / ticks), starts within ~2.5 s, no "staring at the
     floor".

Send `summary.json`. Its `gaze.seen_sweep` holds `{checks, held, blind, looks}`, `gaze.sweep_looks` the glances, and
the tick log `held` counts `sweep` / `sweep blind`.

## 11. nav-goto3: the vendor's padding off, in sim, and a hybrid go_to (12-18 / 12-20)

Branch `nav-goto3` (from g2-runtime 116afdba). Not merged, not pushed. The user approved turning the vendor's
collision padding off ("theirs seems really high and we need that accuracy; run our own tests for that in sim").
Every bench run here was on the Mac (1 worker per run, at most 2 at once). The Spark was unreachable on 12-18 and was
used on 12-20 only for the twin scorecards.

**Short answer.**
- **Padding.** One vendor number sets all of it: `link_to_inflation_radius.base_link` (0.16 m). Lowering it to 0.04 m
  (variant c) made go_to *worse* in the bench: 4-8 contacts per 48 gotos, against 0-2 today. Most were the vendor's own
  turns on the spot (normal_navi at ±1.0 rad/s), which now plan and stop closer to furniture.
- **Our velocity loops in the plain mode** (variant b: no smart check, our layer only, `ROPLAY_NAV_PLAIN=1`) were as
  safe as today: 0-1 contacts, 0 low-box run-overs in go_to, and 1 run-over in 33 follow runs (at margin 0.05).
  Success was the same within noise.
- **Doors** open only at our margin 0.05, and only 1 of 5 straight drive_paths got through in b or c. Without the
  squeeze's squaring up, the 0-20° approach holds at the jamb.
- **Hybrid go_to (GOTO3).** Success equals today's (0.333 / 0.354 / 0.271 for a / b / c, against 0.333), with more
  contacts (6 / 6 / 9, against 1). **It fails the gate and stays behind `ROPLAY_NAV_GOTO3=1` (off). Not recommended.**
- **Speed:** normal_navi at 0.7 m/s had one contact in each of two runs. At 0.5 m/s, with our watch's band kept at
  0.7, it had none, at the same success. **Recommend 0.5 for go_to** (11.5); the user decides.

### 11.1 What the padding is, and how the bench models it

From the read-only vendor params (nav_doorway §2), the sphere model's base inflation `i` feeds every vendor check:

| what | today (i = 0.16) | as a function of i | where in our code |
|---|---|---|---|
| the smart mode's side envelope past our footprint | 0.15 m | 0.15 − (0.16 − i) | `smooth.VENDOR_SIDE`, `fake_vendor.smart_side` |
| the smart mode's hold ahead | 0.40 m (measured) | 0.40 − (0.16 − i) (GUESS: the front sphere's reach) | `smooth.VENDOR_HOLD` / `HOLD_GAP` (+5 cm), `goto2.ENV_HOLD` |
| normal_navi's goal margin | 0.62 m | 0.46 + i | `arrive.VENDOR_GOAL_CLEAR`, `STANDOFF_CLEAR` (+7 cm) |
| normal_navi's path margin (the fake's circle) | 0.62 m | 0.62 − (0.16 − i) | `fake_vendor.plan_clear` |
| normal_navi's side need in a door | 0.498 m a side | 0.318 + i + 0.02 | `fake_vendor.door_side` (new: no 0.75-0.90 m door passes at 0.16; at 0.04 doors from 0.76 m do) |
| normal_navi's own stop ahead | 0.25 m (GUESS) | 0.25 − (0.16 − i) | `fake_vendor.navi_stop` |

The costmaps' `inflation_layer` (0.85 m, cost scaling 10) only shapes costs (MPPI slow-down, navfn's middle-seeking).
It is no hard limit and is not modelled.

Code:
- `roplay/runtime/navigation/vendor_pad.py` holds all of the table above.
- `ROPLAY_VENDOR_BASE_INFLATION` (unset = 0.16 = today, bit for bit; test_nav_goto3) makes arrive, smooth and goto2
  follow a changed robot_node.yaml.
- `ROPLAY_NAV_PLAIN=1` is variant b. drive_path, go_around, back_off and follow request mode 0. Our watch then looks
  at the whole body height (`ObstacleWatch.band` = `smooth.BODY_BAND` 0.05-1.8 m), because the vendor's 3-D check is
  off. The squeeze and goto2's envelope cap are off, and our hold gap is `smooth.PLAIN_HOLD_GAP` 0.15 m.
- Bench: `Knobs.vendor_infl`, `Knobs.plain`, `Knobs.navi_vx`.
- `scripts/nav_simbench.py --grid --pads a,b,c --margins 0.15,0.10,0.05` adds new per-row metrics:
  - `false_hold`: a `blocked` end with ≥ 0.30 m of truly free floor straight ahead;
  - `free_ahead`;
  - `vendor_spin_s`: the seconds normal_navi turned on the spot, unchecked by us.

  `--env K=V` and `--no-real` were added too.
- Bench fix: `Rig.put` now waits 1.5 s, not 1.0. At 1.0 s, a drive starting at once read the teleport as 2.3 m/s and
  stopped for "overspeed".

Our margin m sets `watch.SIDE_MARGIN`, `watch.STOP_MARGIN`, `real_nav.STOP_MARGIN`, the squeeze's margins and the
plain hold gap. In the smart mode the hold gap stays at least the vendor's hold + 5 cm (below it we would push into the
vendor's dither).

### 11.2 Padding variants × our margin (8 + 8 generated rooms; `results/nav_simbench/goto3_grid.json`)

a = today. b = our velocity loops in the plain mode. c = vendor inflation 0.16 → 0.04. Today's default margin is 0.05
side / stop with HOLD_GAP 0.45 (smart).

Columns:
- contacts = contact events (follow: robot-caused);
- min gap = the least footprint-to-anything over the driven rows (10th percentile in brackets);
- false holds = blocked ends with ≥ 0.30 m truly free ahead.

Noise: goto ±0.05, follow ±0.1 (one room = 0.09).

| task | pad | margin | success | contacts | low-box run-overs | min gap (p10), m | false holds | mean t, s |
|---|---|---|---|---|---|---|---|---|
| goto (48) | a | 0.15 | 0.250 | 0 | 0 | 0.020 (0.063) | 11 | 14.0 |
| | a | 0.10 | 0.271 | 2 | 1 | −0.054 (0.044) | 6 | 14.7 |
| | a | 0.05 | 0.292 | 1 | 0 | −0.054 (0.052) | 8 | 15.2 |
| | b | 0.15 | 0.250 | 0 | 0 | 0.015 (0.064) | 14 | 14.3 |
| | b | 0.10 | 0.250 | 0 | 0 | 0.002 (0.049) | 11 | 14.6 |
| | b | 0.05 | 0.312 | 1 | 0 | −0.004 (0.040) | 7 | 15.7 |
| | c | 0.15 | 0.188 | **8** | 1 | −0.080 (−0.010) | 16 | 12.9 |
| | c | 0.10 | 0.208 | **4** | 1 | −0.047 (−0.001) | 11 | 12.9 |
| | c | 0.05 | 0.250 | **4** | 1 | −0.112 (0.001) | 9 | 14.0 |
| doorway (5) | a | any | 0.0 | 0 | 0 | 0.164 | 5 | 11-12 |
| | a, tight (squeeze) | 0.15 / 0.10 / 0.05 | 0.0 / 0.0 / 0.2 | 0 | 0 | 0.075-0.078 | 5 / 5 / 4 | 23-32 |
| | b | 0.15 / 0.10 / 0.05 | 0.0 / 0.0 / **0.2** | 0 | 0 | 0.164 / 0.108 / 0.063 | 4 | 9-10 |
| | c | 0.15 / 0.10 / 0.05 | 0.0 / 0.0 / **0.2** | 0 | 0 | 0.164 / 0.154 / 0.093 | 5 / 5 / 4 | 9-10 |
| follow (11) | a | 0.15 / 0.10 / 0.05 | 0.364 / 0.545 / 0.636 | 0 | 0 | 0.065 / 0.100 / 0.073 | – | 30-32 |
| | b | 0.15 / 0.10 / 0.05 | 0.455 / 0.455 / 0.545 | 0 / 0 / **1** | 0 / 0 / **1** | 0.042 / 0.036 / −0.046 | – | 29-32 |
| | c | 0.15 / 0.10 / 0.05 | 0.455 / 0.455 / 0.545 | 0 | 0 | 0.103 / 0.064 / 0.047 | – | 28-32 |

Reading it:

**c (vendor inflation lowered) is the one that hurts.**
- Its goto contacts are the vendor's own motions: mostly normal_navi turning on the spot at ±1.0 rad/s (its start, a
  replan, its goal), and two of its 0.36-0.44 m/s drives brushing a corner.
- The cause is that its paths and goals sit 12 cm nearer furniture, and nothing of ours checks those turns. On
  procthor 6 the same corner is met at every margin.

**b (plain mode, our layer only) is as safe as today.**
- goto: 0-1 contact (one vendor spin at b/0.05, procthor 13), 0 run-overs.
- doorway: 0 contacts, closest 0.063 m at margin 0.05.
- follow at 0.05: 1 low-box run-over, a front corner at w 0.5 (procthor 1).

**Our margin.** 0.05 passes most and stays safest overall, and 0.15 holds most (false holds 11-16 in goto). The
§5 sweep said the same at ≤ 0.3 m/s.

**Doors don't open by the padding alone.**
- b / c at 0.05: 1 of 5.
- The other four are false holds at the jamb. Our side margin plus the 0-20° approach leaves no straight passage, and
  only the squeeze squares up and centres (a, tight: same 1 of 5 at 0.05).
- Opening doors needs the squeeze's line-up in the plain mode too. Not built here.

**Recommendation for padding:**
- In sim, (b) is the safe way to take the vendor's padding out of *our* drives;
- (c), lowering the vendor's own number, is not, as long as normal_navi turns on the spot unchecked.

### 11.3 The hybrid go_to (ROPLAY_NAV_GOTO3=1, off)

`roplay/runtime/navigation/goto3.py` + `real_nav._goto3_leg`:
1. **Way in.** Over the place's spot and shifts of ±0.35 / ±0.70 m along a seen table's face, it picks a handover
   1.0-1.8 m back (±0.35 / 0.7 rad fans). The handover must keep `STANDOFF_CLEAR` from the LiDAR, floor-watch and
   place-box points, and its straight line to the lead-in must keep 0.43 m (+ the smart envelope in the smart mode)
   from them. If none qualifies, or the place is within 2 m, it falls back to today's drive.
2. **Our pre-turn.** It turns to the first heading of our own route (the replanning core's planner on what the sensors
   see now) by drive_path on the spot, with the turn guard and seen_sweep on it. A held pre-turn means no vendor leg.
3. **normal_navi to the handover**, facing the way in. It slows to its own goal, with no cancel roll. While it drives,
   the footprint marks seen_sweep's driven cells, so the next loop gets no free start circle.
4. **Our straight leg** (drive_path) to the lead-in (smart mode) or to the stand-off (plain). If the place's own face
   holds it (goto2.held_by_the_place), the final approach goes on from there.
5. normal_navi refused, blocked or no path: our planner (go_around) from where it stopped.

Before → after, goto, 8 + 8 rooms + robot 1's real room (3 seeds). before = the branch with the flag off
(`goto3_base.json`).

| run | success (48) | real room | contacts / run-overs | false holds | vendor spin s / goto | mean t, s | statuses |
|---|---|---|---|---|---|---|---|
| before (flag off) | 0.333 | 8/9 | 1 / 1 | 3 | 2.85 | 16.3 | done 24, blocked 22, unseen 9, failed 1, unresolved 1 |
| GOTO3 v1, pad a (a straight leg from anywhere) | 0.208 | 5/9 | 5 / 5 | 15 | 0.46 | 37.4 | failed 12 (legs through furniture) |
| **GOTO3, pad a** | 0.333 | 8/9 | 6 / 6 | 7 | 2.41 | 31.7 | done 25, blocked 19, failed 3 |
| **GOTO3, pad b** (plain) | 0.354 | 8/9 | 6 / 6 | 7 | 2.33 | 32.5 | done 27, blocked 19, failed 1 |
| **GOTO3, pad c** (0.04) | 0.271 | 8/9 | 9 / 3 | 11 | 2.06 | 30.6 | done 22, blocked 24, failed 1 |

What it shows:
- **The way in is the problem, not the speed.**
  - A clear straight corridor to the stand spot was found in only 15-19 of the 38 driven gotos. The 12-18 bench's low
    boxes sit on the line from home to a station by construction.
  - Where GOTO3 drove its legs, success was 8 / 15 (a) and 10 / 19 (b), about today's rate. The rest took today's
    path.
- **The pre-turn did its job** where it ran. The vendor's spin time fell from 2.85 s to 0.46 s a goto in v1. But
  normal_navi still turns at its own replans and at its goal, and those turns carried most of the contacts (w ±1.0 at
  v 0). The spin time is back to ~2.4 s once today's path is taken for half the gotos.
- **Going round in the last metre is where contacts come from.**
  - First version: our planner's ladder (mark, replan, back up) turned on the spot beside 21 cm boxes the base LiDARs
    barely see that close (robot 12-15: a 21 cm box gave 7 points at 0.75 m) and no head pose sees beside the base.
  - The seen-sweep start circle (§10, a GUESS) let those turns go. This is §10.7's open point.
  - The final version only goes round when the vendor's leg failed. Run-overs fell, but not to today's 1.
- **Gate: not passed.** Success is up 0.00 / +0.02 / −0.06 (noise ±0.05), and contacts went up. It stays behind the
  flag, off, and is not recommended for the robot.

**explore_go** (9 rooms with the station in another room; `goto3_explore_base.json`, `goto3_explore_b.json`):

| run | success | explore found the station | go_to after it | contacts | mean t, s |
|---|---|---|---|---|---|
| flag off (today) | 0 / 9 | 5 / 9 (18-67 s) | blocked 5 (low boxes 0.45-0.67 m ahead, the vendor's wait) | 0 | 123 |
| GOTO3 + plain (b) | 0 / 9 | **2 / 9** | blocked 2 | 0 | 258 |

In the plain mode the explorer ended "no frontier left" in 5 rooms without seeing the station. The whole-body band
(0.05-1.8 m) puts table tops and shelf edges into its obstacle points too, which is likely why. So b is no help to
exploration as it stands. Neither variant opens the doors to other rooms (11.2): that is the plain-mode line-up's job.

### 11.4 What would move go_to (not built; for the owner of the next round)

1. **Check the vendor's turns, or take them away.** Every contact in c and most in a / b are normal_navi turning on
   the spot. Two ways:
   - goals whose final yaw equals the arrival heading (no goal turn), with our own turn after, checked;
   - asking AgiBot whether the `spin_to_*` behaviour-tree steps (`common/spin_to_goal*.yaml`) can be turned off.
2. **The squeeze's line-up in the plain mode** for doors (11.2): square up and centre, then pass at our 0.05 margin.
3. **Low boxes beside the base** need evidence before any turn there. The start-circle GUESS is the hole the GOTO3
   run-overs went through.

### 11.5 Speed: normal_navi's 0.7 m/s

The bench brakes every stop, a cancelled normal_navi included, at the measured-unknown 0.5 m/s² after 0.15 s
(Knobs defaults, cancel_brake = brake). Our cancel now comes earlier (§8: the latency band). go_to (flag off), the same
19 rooms:

| normal_navi top speed (our watch assumes) | success (48) | real room | contacts / run-overs | what was touched | false holds | mean t, s |
|---|---|---|---|---|---|---|
| 0.7 (0.7), run 1 (`goto3_base.json`) | 0.333 | 8/9 | 1 / 1 | a low box, v 0.36 m/s after our cancel (procthor 4) | 3 | 16.3 |
| 0.7 (0.7), run 2 (`goto3_speed07b.json`) | 0.271 | 8/9 | 1 / 0 | a shelf corner at a vendor spin, v 0 (procthor 6) | 9 | 15.2 |
| **0.5 (0.7)** (`goto3_speed05.json`) | 0.312 | 8/9 | **0 / 0** | – | 19 | 16.3 |
| 0.5 (0.5) (`goto3_speed05_watch05.json`) | 0.312 | 8/9 | **5 / 5** | low boxes driven over at 0.19-0.50 m/s: no cancel at all | 6 | 18.5 |

**Recommendation: go_to at 0.5 m/s, and keep our watch's band at the 0.7 assumption.**
- At 0.7, each of two runs had one contact. The rule "0.7 only with zero contacts" is not met.
- At 0.5 with the watch kept at 0.7: 0 contacts, success the same within noise, about the same time.
- What it costs: more false holds (19), because the band at 0.7 is longer than a 0.5 m/s drive needs.
- **Don't** shrink our band to the slower speed (`ROPLAY_NAV_NAVI_VX=0.5`). With the shorter band the floor watch's
  late low-box confirmations (0.5-0.7 m ahead) fell inside it, and 5 boxes were driven over.

The robot change, if the user agrees (speed caps are the user's call; nothing changed):
- `common/mppi_controller_omni.yaml` `vx_max: 0.7 → 0.5`, in the same params directory as 11.6, with the same
  backup, restart and restore steps;
- leave `ROPLAY_NAV_NAVI_VX` unset.

`ROPLAY_NAV_NAVI_VX` (new, unset = 0.7) is the vendor top speed our watch assumes. It is never above 0.7, and per the
row above it should stay at 0.7.

### 11.6 The robot change for the morning (with the user present; nothing was done on the robot)

**First: variant b, our code only (the bench's pick).**
- Set `ROPLAY_NAV_PLAIN=1` in the nav lane's environment on the Thor (roplay_src, the update recipe).
- No vendor file changes, and no restart beyond our own process.
- Undo: unset it.
- Test, supervised, e-stop in hand, arms in the carry pose:
  - drive_path past a box 0.15 m beside the way: it should pass, where the smart mode held;
  - drive_path at a box ahead: it should stop ~0.15 m short (`PLAIN_HOLD_GAP`), not 0.45;
  - someone steps in at 1 m: it should stop. Our watch is the only stop now;
  - a table top over the way: it should hold (the body band 0.05-1.8 m).

**Only if the user wants the vendor's own padding lower anyway (variant c; the bench says no while normal_navi turns
unchecked).**
- File, on the Thor: `~/app/bin/navigation/share/bringup/params/g02/robot_node.yaml`. Robot 1 runs config `g02`;
  `bin/g02/robot.yaml` overrides only the urdf / end model / whole-body provider, not the inflation.
- Key: `sphere_decomposition.link_to_inflation_radius.base_link`, **0.16 → 0.04**. It is the only `base_link: 0.16`
  line. `link_to_max_radius.base_link: 0.4` and `deduction_link_to_inflation_radius.base_link: 0.0` are left alone.

1. Back up:

       cd ~/app/bin/navigation/share/bringup/params/g02
       cp -p robot_node.yaml robot_node.yaml.bak_1220 && sha256sum robot_node.yaml robot_node.yaml.bak_1220

2. Change exactly that line, and check it:

       sed -i 's/^    base_link: 0.16$/    base_link: 0.04/' robot_node.yaml
       diff robot_node.yaml.bak_1220 robot_node.yaml

   The diff must show exactly one line, 0.16 → 0.04.
3. Restart: the nav params are read when the navigation stack starts, so **a restart is needed**. We have never
   restarted `quark_navigation` alone (agibot_self_answers_1208 §A3: no known launcher command), so the verified way
   is a full robot power cycle. Wait for localisation (`loc_state` 0, confidence ≥ 50) before any drive.
4. Our side: `export ROPLAY_VENDOR_BASE_INFLATION=0.04`. arrive's stand-offs move to 0.57 m, the smart envelope to
   0.03 m and the hold to ~0.28 m (GUESS).
5. Check, supervised, at a box:
   - drive_path (smart mode) at 0.2 m/s toward a box: the hold should come at ~0.28 m, not ~0.40. If it doesn't, the
     hold isn't the sphere model and the env value is wrong: restore;
   - normal_navi past a table corner, watching its turns on the spot;
   - a goal 0.55 m from the table, which was "No valid path" before.
6. Restore:

       cp -p robot_node.yaml.bak_1220 robot_node.yaml

   Then power-cycle and unset `ROPLAY_VENDOR_BASE_INFLATION`.

This is lost on a vendor update. Tell AgiBot (nav_doorway §3 b).

### 11.7 The gates

| gate | result |
|---|---|
| go-to success clearly up (±0.05) | **no**: 0.333 → 0.333 / 0.354 / 0.271 (GOTO3 with a / b / c) |
| contacts and low-box run-overs 0 | **no** with GOTO3 (6 / 6 / 9). The defaults are unchanged (1, as in §8) |
| `nav_scorecard.py` twins (smooth, room1, replan), Spark, branch vs 116afdba | **PASS**, defaults (`results/nav_scorecard/g3_default.json` vs `g3_base.json`) and with `ROPLAY_NAV_GOTO3=1` (`g3_flag.json`, room1 rerun). Every metric is equal or within noise: steer_revs 1.054 → 1.018, closest_robot 1.199 → 1.209, room1 16/24, 8/8, 5/8 (flag: 6/8), replan 29/52, 0 contacts. The FAILs are the baseline's own (cmd/desire 0.895, give-way settle, room1 on map 4) |
| `nav_scorecard.py` real | not run: the recordings aren't on the Spark and the Mac was busy. The follow loop's defaults are bit-identical (test_nav_goto3: `_vel_mode` smart, band None, hold gap 0.45) |
| `floor_scorecard.py` sim compare vs `sim_lowbox.json` | **nothing worse**: identical numbers (`results/nav_floor/sim_goto3.json`; the floor watch is untouched) |
| behind a flag | GOTO3 (`ROPLAY_NAV_GOTO3=1`), plain (`ROPLAY_NAV_PLAIN=1`), inflation (`ROPLAY_VENDOR_BASE_INFLATION`): all off / today by default |

### 11.8 Files

- New:
  - `roplay/runtime/navigation/vendor_pad.py`;
  - `roplay/runtime/navigation/goto3.py`;
  - `tests/test_nav_goto3.py` (12 tests: today's numbers unchanged, apply / restore, plain mode and the body band, the
    fake planner's doors by inflation, the handover, the first heading).
- Changed:
  - `real_nav.py`: `_vel_mode`, the plain band reset in `_end_remote`, `navi_vx`, `_goto3_leg` / `_route_heading` /
    `_goto3_obstacles` / `_on_face`, and seen_sweep driven marks during normal_navi under GOTO3;
  - `smooth.py` (`hold_gap()`, `PLAIN_HOLD_GAP`, the env), `watch.py` (`band`), `arrive.py` / `goto2.py` (the env);
  - `fake_vendor.py`: padding attributes, doors, `navi_spin_s`;
  - `simbench_world.py` (Knobs, `Rig.put` 1.5 s) and `scripts/nav_simbench.py`.
- Not touched: safety.py, motion_gate.py, rehearsed.py, orchestrator/tools.py, sim/skills.py, follow.py,
  follow_avoid.py, real_g2.py, table_live.py, brain.py, home.py, vendor files, speed caps.
- Results in `results/nav_simbench/`:
  - `goto3_grid.json` (the padding grid);
  - `goto3_base.json`, `goto3_a_v1.json`, `goto3_a.json`, `goto3_b.json`, `goto3_c.json`;
  - `goto3_speed05.json`, `goto3_speed07b.json`, `goto3_explore_*.json`.

## 12. nav-giveway2: back off to the stand-off over floor with evidence (12-18 → 12-20)

The user asked that when the person walks at the robot during follow-me, it back off to 1.1-1.3 m again, and that it
never reverse onto a box. Work is on branch `nav-giveway2` (from g2-runtime 116afdba, seen-sweep on by default). It is
not merged and not pushed. Everything ran on the Mac with 2 workers: the Spark was unreachable on 12-18, and by the
time it answered on 12-20 the runs were done.

**Short answer.** Behind `ROPLAY_GIVEWAY_SEEN=1` (default **off**), a reverse goes over any floor with seen_sweep's
evidence (seen clear by the floor watch, under the base's own footprint, the start circle) and over nothing else. The
trail's extra 10 cm off-trail step is gone. With no evidence behind, the robot holds and says *"I can't back up any
further: I haven't seen the floor behind me."* No head pose can see that floor, so there is never a glance back.

- **Honest bench (8 + 8 rooms, 11 follow runs each):**
  - Reversed beyond evidence: 0.10 / 0.44 m a run before, **0 in all four final runs**.
  - Give-way settles: unchanged, mean 1.40-1.45 m.
  - No run-overs and no robot-caused contacts, either way.
- **The scorecard twin's give-way settle gets worse: 0.948 → 0.896 m.** In `follow_walk_in` the person walks the
  robot back past where it started. The twin has no floor evidence behind that start: it has no gaze head and no
  floor watch, and the robot never faced that way. The old 0.948 m used 2.8 cm of floor without evidence plus the
  trail's centre-line tolerance. To settle at 1.1-1.3 m there, the robot would have to back ~0.3 m onto floor nobody
  has seen, and that is exactly what the user ruled out.
- So not every row is equal or better, and **the flag stays off**.

### 12.1 The rule

Code: `seen_sweep.SeenSweep.reverse_room` and `rear_look`; `real_nav._follow_smart`.

Each reverse tick of follow (giving way, or backing out when boxed in) works out how far straight back the footprint
can go with every swept point on floor with evidence.

- **The strip.** It runs from the rear edge (+ MARGIN 2 cm) back 0.6 m (`REV_LOOK_M`), at the footprint's own width
  (`REV_SIDE` 0).
  - MARGIN is the odometry's error over a *turn*. A reverse is sent with w = 0, and a heading off from the poses it
    drove shows up in the exact footprint test as floor outside them.
  - With MARGIN at the sides as well, the robot's own trail had no evidence 2 cm outside its width, and it could
    never back up.
- **The evidence is seen_sweep's rule for turns, less one kind:**
  - **seen clear**: within 20 s, with nothing seen in the band there since;
  - **driven**: under the footprint at a kept pose at most 60 s old, or the cell wholly under it;
  - **the start circle**: §10.3's GUESS;
  - the 2 x 2 block rule.
- **Seen lately does not count here.** For a turn it counts because the floor watch's memory holds what is there and
  the turn guard reads that memory. But the memory keeps only what lies ahead of base_link, and a straight reverse is
  not the turn guard's to check.
- **The room** runs up to the nearest part of a cell without evidence, measured on the cell's square.
- **The speed** stops inside that room even though the base answers late. The room is cut by what the reverse in
  flight still covers (LAT_CMD + a tick), and `backing.reverse_speed_lat` caps the speed so that
  v·0.2 s + v²/(2·0.5) ≤ room. Without these, the bench overran the evidence by 1-2 cm in 2 of 4 runs (§12.3).
- **Things standing up behind** are the rear LiDAR watch's job, as before.
- **No evidence, and the person keeps coming** (`giving way` at speed 0): `rear_look` asks whether any head pose sees
  those cells. It checks the yaw limit ±70°, the lowest pitch 0.4712, the view-edge margins and the floor watch's
  region.
  - Behind the base the answer is always no. Even the camera alone, without the region rule, sees 0 % of the strip
    (`test_the_strip_behind_is_out_of_every_head_pose`).
  - So the hold is `rear blind`, and the line is said once per give-way, at most every 20 s.
  - The glance path (`rear look` → `GazeScheduler.request_sweep`) is wired up but never fires with today's head.
- **Backing out when boxed in** ends where the evidence ends (`REV_END_M` 3 cm), not at the trail's end + 10 cm. The
  planner's follow then takes over, as it did at the trail's end before.

**Why these windows.** The floor right behind a give-way is floor the robot just drove over toward the person.

- At 0.3 m/s, floor 0.4-1.0 m ahead of the centre (what the floor watch sees) is behind the rear edge after 2.7-4.7 s.
  So floor seen clear and then driven past is well inside 20 s, and the footprint keeps it for 60 s.
- Seen clear adds what the footprint never covered: floor beside the path, or behind the robot once it has turned to
  face the person. That is where the trail's centre line ±12 cm was a guess.
- The residual risk is the same as for turns and the trail: a low box put down behind a robot whose person stands in
  front of it, within 20 s of the head seeing that floor (60 s of the base covering it), and the robot then backs onto
  it at ≤ 0.15 m/s.
- These are seen_sweep's own constants (`SEEN_CLEAR_S`, `DRIVEN_S` = `TRAIL_AGE_S`), not loosened.

### 12.2 The measure: reverse beyond evidence

`RealNavDriver.rev_beyond_m` is also written to each follow's events as `reversed beyond evidence X m`.

- **When it counts:** on each tick where our reverse is on, or the base is braking from one (0.6 s).
- **What it counts:** how far the bare footprint went back since the last tick, minus `reverse_room` at the last pose.
  That room uses margin 0 and the evidence as it was before this tick marks anything.
- **Which evidence:** the same object in both modes. In the twins, which have no gaze, that is a driven-only
  `seen_sweep.driven_only()`.

The bench rows carry:
- `rev_beyond_m`;
- `giveway_settle` (`nav_card.settle_gaps`: the gap 2 s after each give-way ended) and its least;
- `giveway_rev_ticks`;
- `giveway_held_evidence` (ticks held `trail` / `rear blind` / `rear look`);
- `giveway_held_rear`.

### 12.3 Before → after: the honest bench

Settings: gaze head on, 11 follow and 5 give-way rooms (`--full --proc 8 --procthor 8 --tasks follow,giveway`), Mac,
2 workers. Off is the branch with the flag off, which is behaviour-identical to g2-runtime.

| follow | success | robot contacts | low-box run-overs | least person gap | give-way settles (n, mean, least) | reversed beyond evidence (m) | held for evidence (ticks) | following | head down |
|---|---|---|---|---|---|---|---|---|---|
| off a / b | 0.636 / 0.455 | 0 / 0 | 0 / 0 | 0.228 / 0.250 | 12, 1.451, 1.158 / 13, 1.446, 1.213 | **0.103 / 0.441** | 36 / 36 (`trail`) | 0.545 / 0.544 | 0.202 / 0.222 |
| **on, final (af48e918) e / f** | 0.545 / 0.545 | 0 / 0 | 0 / 0 | 0.232 / 0.250 | 15, 1.435, 1.155 / 15, 1.400, 1.163 | **0 / 0** | 34 / 61 (`rear blind`) | 0.578 / 0.587 | 0.235 / 0.206 |
| **on, final g / h** | 0.545 / 0.455 | 0 / 0 | 0 / 0 | 0.250 / 0.250 | 13, 1.410, 1.190 / 17, 1.419, 0.893 | **0 / 0** | 86 / 48 | 0.566 / 0.540 | 0.231 / 0.199 |
| on, without the latency terms a / b | 0.545 / 0.545 | 0 / 0 | 0 / 0 | 0.250 / 0.239 | 14, 1.445, 1.145 / 14, 1.453, 1.236 | 0 / 0 | 259 / 72 | 0.558 / 0.584 | 0.218 / 0.220 |
| on, without the latency terms c / d | 0.636 / 0.455 | 0 / 0 | 0 / 0 | 0.250 / 0.250 | 14, 1.431, 1.164 / 16, 1.425, 1.218 | 0.020 / 0.013 | 79 / 65 | 0.640 / 0.569 | 0.228 / 0.211 |

**give-way task** (drive_path with a polite walker, 5 rooms; it doesn't reverse): 1.000 success, 0 contacts, least
person gap 0.249-0.251 in every run, on and off.

Reading it:
- **Reversed beyond evidence: 0.10-0.44 m a run → 0.**
  - Before, the worst room was proc 2 at 0.35 m. That came from the trail rule: its off-trail step, and the rear
    edge's centre point counting as driven within 12 cm of the trail while the corners lay outside it.
  - Proc 3, proc 7, procthor 1 and procthor 6 had 1-6 cm each.
- **Give-way settle is unchanged**: mean 1.40-1.45 vs 1.45, least 1.155-1.19 vs 1.158-1.213.
  - One settle under 1.1 m, in on h: proc 3, 0.893, held `rear blind`. There the person walked it back onto floor
    nothing had seen.
  - The off code has the same kind. An earlier proc-only pair of runs (before ProcTHOR data was linked in) had
    0.832 and 0.975 settles in proc 2 and proc 3 with the flag off.
  - In these rooms the person mostly comes back along the robot's own way, and the floor there has evidence.
- **The cost.** More ticks are held for evidence in some runs (34-259 vs 36), each a give-way stopping where the
  evidence ends. Success, following and head down move within the bench's ±0.1 noise.
- **Run-overs and robot contacts: 0 in every run.**

### 12.4 The scorecard (`scripts/nav_scorecard.py`) and the floor card

Base: `giveway2_off_full` (the branch, flag off, all sections). New: `giveway2_on_full` (real section) and
`giveway2_on_final` (smooth and replan at af48e918). The real section needs `ROPLAY_TWIN_STALE_OK=1` and the built
`data/twin` model in a worktree.

| metric | off | on | note |
|---|---|---|---|
| real (10 recorded runs, the shadow) | following_open 0.968, cmd/desire 0.799, searching 0.025, turn holds 10, track jumps 1, closest 1.055 | **identical in every row** | the replay is open loop and its give-ways barely reverse |
| twin.smooth.giveway_settle | 0.948, 0.949 | **0.896, 0.896** | **WORSE**: the walk-in scene backs past its start (above) |
| twin.smooth.closest_robot | 1.217 | 1.206 | |
| twin.smooth.swivels / steer_revs_s | 48 / 0.997 | 47 / 1.168 (another run: 55 / 1.008) | off rerun against off: 53 / 1.063, also marked WORSE. Noise from the drive_path scenes, as in §9.5 |
| twin.smooth.unnamed | 0 | 55 (another run: 0) | `follow_dead_end` seed 1, see below |
| twin.smooth.contacts | 0 | 0 | |
| room1 / replan | 24/24, 8/8, 8/8 / 29/52, 0 contacts | the same | |
| gate | | **FAIL: giveway_settle**; unnamed and steer_revs as explained | |

**`follow_dead_end`.** The robot is boxed in and has to back out past where it started. With the flag on, seed 0
backs out, turns and follows. Seed 1 backs to the end of the evidence and hands over to the planner's follow (end gap
2.2-3.2 m, `boxed in: going round`). Before, it backed 8 cm beyond the evidence and got out by itself. The 28-29
"unnamed" ticks per run are the planner's own 0.3 m back-up after the handover: the replanning loop logs no
controller desire, so the card reads its reverse as a throttle. That back-up is the replanning core's (trail-based,
not under this flag, and shared with go_to: nav-goto3's lane). A finding, not changed.

`scripts/floor_scorecard.py compare`, real and sim (`results/nav_floor/{real,sim}_giveway2.json` vs `*_lowbox.json`):
**nothing worse**, with identical numbers. The floor watch is untouched.

### 12.5 The gate, and what's left

- **The flag stays off.** `ROPLAY_GIVEWAY_SEEN=1` turns it on (`backing.SEEN_DEFAULT`). The scorecard twin's give-way
  settle is worse beyond its 0.03 noise.
- **Why the twin can't be brought back honestly.** `follow_walk_in` asks the robot to back ~0.3 m behind its start, on
  floor nothing ever saw: the twin has no gaze, and on the robot the head faces forward throughout. Under "never
  reverse onto floor without evidence", the settle there is ~0.90 m. Ways forward, for the user to choose:
  - (a) Turn the flag on and accept that in this case it holds at ~0.9 m and says so. The bench says the generated
    rooms lose nothing, and the 0.1-0.4 m a run of blind reversing goes.
  - (b) Get evidence for the start, e.g. the enrol look-around glancing behind. That would be a new GUESS.
  - Changing the scene would loosen a test bar, so I didn't.
- **Finding, not changed: seen_sweep's turn check can use stale poses.** The kept poses are pruned only when a new pose
  is kept. So a base that stands still keeps older poses as driven evidence for a turn beyond `DRIVEN_S`. The reverse
  check applies the age limit; the turn check is as on g2-runtime (that one is for the seen-sweep owner).
- **Finding: the planner's follow and go_to's back-up** (the replanning core's 0.3 m) still use the trail, not the
  evidence.

### 12.6 Files and tests

- `roplay/runtime/navigation/seen_sweep.py`:
  - `reverse_room`, `rear_look`;
  - `seeable_mask` (lifted out of `check`, the same computation);
  - `_unseen` (shared with `check`);
  - `evidence(..., lately=)`, `driven_only()`;
  - `REV_LOOK_M`, `REV_SIDE`.
- `roplay/runtime/navigation/backing.py`: `SEEN_ENV` / `seen_on()` (default off), `reverse_speed_lat`, the rear-blind
  line.
- `roplay/runtime/navigation/real_nav.py`, follow only (`_follow_smart`, `_rev_evidence`, `_rev_beyond`, `REV_END_M`,
  `REV_BRAKE_S`):
  - the reverse room and speed under the flag;
  - the `rear blind` hold and its line;
  - the back-out's end;
  - the measure, in both modes.
  - Nothing on go_to / goto2's paths.
- `scripts/nav_simbench.py`: the give-way columns on follow rows and in the summary.
- `tests/test_nav_giveway2.py`, 9 tests:
  - the room along the driven footprint, not past its start, not after 60 s;
  - off the swath sideways;
  - seen clear behind, and a box seen there;
  - seen lately alone is no evidence;
  - the start circle;
  - the strip behind is out of every head pose;
  - the flag;
  - the twin's give-way never reverses beyond evidence.

  These pass together with test_nav_lowbox, test_nav_follow2 and test_nav_follow3.
- Results:
  - `results/nav_simbench/giveway2_{off_a,off_b,on_a..on_h}.json`;
  - `results/nav_scorecard/giveway2_*.json`;
  - `results/nav_floor/{real,sim}_giveway2.json`.
- Not touched: safety.py, motion_gate.py, rehearsed.py, orchestrator/tools.py, sim/skills.py, real_g2.py,
  table_live.py, brain.py, home.py, goto2.py, the speed caps, any safety or test bar.

### 12.7 Robot test, 3 minutes

Supervised, with someone at the e-stop, on robot 1. Run it only if the user turns the flag on.

    ROPLAY_NAV_GAZE=1 ROPLAY_GIVEWAY_SEEN=1 python scripts/nav_robot.py follow --secs 90

1. **Back along its own way (1 min).** Lead it 2 m straight, turn and walk slowly at it, and stop 0.8 m from the
   bumper.
   - *Expected:* it backs at ≤ 0.15 m/s facing you and settles at 1.1-1.3 m. The events show `reversed beyond
     evidence 0.000 m`, and `held` is never `trail`.
2. **Past its start (1 min).** Before step 1, put a low box (6-10 cm) 0.3 m behind its start. Now keep walking at it
   until it is back where it started, then take one more step.
   - *Expected:* it stops no more than ~0.1 m behind its start (the start circle) and holds `rear blind`. It says
     "I can't back up any further: I haven't seen the floor behind me." once, and never touches the box.
3. **After a turn (1 min).** Lead it 1.5 m, walk round to its left so it turns ~60° to face you, then walk at it.
   - *Expected:* it backs over floor it saw clear while turning, or holds `rear blind` if it never saw that floor.

Send `summary.json`. The events carry `reversed beyond evidence`, and the tick log `held` counts `rear blind` and
`trail`.
