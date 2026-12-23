# nav sim round 12-22: imperfect worlds (sim2-world)

Branch `sim2-world` (base g2-runtime cff5004f). The bench's worlds are now varied and imperfect. Nav code is unchanged.

## What changed

New modules:
- `roplay/runtime/navigation/simbench_materials.py`: the material table. It covers matte, wood, carpet, glossy, dark,
  glass, mirror, metal and sunlit. Each one sets the effect on the two Mid-360s (return probability `p0·cos^k`,
  per-metre dropout, glass pass-through, one-bounce mirror ghosts) and on the head depth (holes, see-through/mirrored
  range, glossy -15..+25 %, sunlit noise ×k). Every value is a range tagged `published`, `measured` or `guess`, with
  links in `SOURCES`. The floor table covers wood, tile, carpet, rug, dark, glossy and concrete, each with brake ×,
  twist gain (slip), odometry scale and yaw drift. All floor values are **guess**. A `severity` setting in [0, 1]
  samples every parameter at the same quantile of its range. `MaterialFx` ties all of this to a running sim. Glass goes
  in geom group 3, so the depth render sees through it.
- `simbench_worlds.py`: `WorldKnobs` holds named knobs, each with a range in `KNOB_RANGES`, plus `to_dict()` and
  `buckets()`. `perturb()` adds the following:
  - wall-mounted cabinets, shelves and panels at 0.62-1.5 m, sticking out 0.10-0.30 m (ADA allows 0.10)
  - mirrors and free-standing glass
  - stools, chairs and tripods on 0.6-2 cm legs
  - door sills, open door leaves (70-110°) and doors narrowed to 0.66-0.92 m
  - rugs with a 1-3 cm lip, 1 cm cables and sunlit patches
  - per-room floor kinds
  - odd placements: a box half in a doorway, a chair pulled out on the route, a box at 30-60°
  - a board leaned on a wall
  - extra clutter, ±8° furniture yaw, and LiDAR mount tilt 0-1° plus a 0-2° floor slope

  Every station keeps a path from home unless the knob is a deliberate narrowing. `World.expect` marks each station
  `reach` or `refuse` (refuse = behind a gap under 0.72 m). `install(rig)` wires the materials, the floors (per-step
  brake, slip, odometry drift; the twist lag stays at 0.15 s) and the mount tilt into the rig.
  `vendor_glass=none` (sampled 50/50, **guess**) drops glass from the fake vendor's map and collision check.
- `simbench_archetypes.py`: five room kinds. **office**: desk rows with 5-star chairs pulled out. **cafe**: an
  overhanging counter, pedestal tables, black stools. **corridor**: 1.1-1.8 m wide, with rooms off it and
  benches/fountains. **lobby**: a glass partition, a reception desk with an overhanging top, sofas, plants with
  canopies. **warehouse**: shelving aisles 0.9-1.6 m, boxes poking out of decks, pallets.
- New scenario sources: `office`, `cafe`, `corridor`, `lobby`, `warehouse`, `proc2` and `procthor2`. The old sources
  are unchanged: the `procedural(0..7)` digest is identical before and after.

Small hooks in files other agents own:
- `house_twin.py`: `Solid.material`; `footprints()` leaves out `floor_feature` (rugs, sills and cables are never a
  contact). `HouseSim.apply_material(hits)` is an identity unless `material_fx` is set, and is called after the LiDAR
  cast. **This is a minimal local version of sim2-realism's hook. The realism agent should keep the signature
  (`hits` = {origin, dirs, dist, geomid}) or call `MaterialFx.lidar(sim, hits)` from theirs.**
- `simbench_world.py`: `Rig` calls `_install_world(self)`, which does nothing without `sc.world`.
- `simbench_rooms.py`: `Scenario.world`, `_finish(counts=)` (same draw order), dispatch, cache hash.
- `scripts/nav_simbench.py`: `--kinds office:5,...` and `row["world"]` (knobs, buckets, expect) so sim2-infra can
  bucket.

## Baseline (current nav code, Spark, 3 workers, 187 jobs, 504 s)

The `proc`/`procthor` rows are the control: the same tasks on the old worlds. Data:
`results/nav_simbench/sim2-world/baseline_1222.json`, buckets in `baseline_1222_buckets.txt`.

| source | goto ok | goto runs with a robot contact | follow ok |
|---|---|---|---|
| proc (control) | 3/10 | 0/15 | 2/5 |
| procthor (control) | 6/14 | 1/15 | 1/2 |
| proc2 | 2/10 | 2/15 | 2/5 |
| procthor2 | 4/14 | 3/15 | 0/1 |
| office | 3/10 | 0/15 | 1/3 |
| cafe | 5/15 | 3/15 | 0/3 |
| corridor | 2/4 | 0/15 | 1/4 |
| lobby | 2/13 | **10/15** | 2/3 (1 contact) |
| warehouse | 3/10 | 3/15 | 2/3 |

(The low goto rate in the control is the bench's known `unseen`/`blocked` level: the fake vendor's 5 s hold. It is
not new.)

Robot contacts, attributed to the nearest solid:
1. **Glass with the vendor not seeing it**: 5 runs, lobby goto and follow. With glass passing through, our LiDAR
   watch has nothing to stop for, so the vendor drives through it. Three more lobby runs end at the glass
   partition's end by the north wall.
2. **Thin legs**: 4 runs. A tripod with 1.2 cm legs (cafe, lobby). The Mid-360 grid plus jitter misses them.
3. **Low boxes 7-10 cm**: 6 runs on box run-overs (warehouse ×3, lobby, cafe). Mostly `metal`/`dark` material, so
   LiDAR dropout plus being under the vendor's 0.10 m costmap floor.
4. A 0.52 m box near a table leg (proc2 4, LiDAR tilt 0.9°).

No contact came from a wall cabinet or overhang yet. Only goto ran near them, and the vendor plans round them from
the truth map. Follow, squeeze and dock in velocity mode are the untested case.

Buckets: robot-contact runs are higher with glass (18/124 vs 4/89), sunlit (15/122 vs 7/91) and severity high (14/88
vs low 7/86). Floors: glossy 6/48, tile 7/31, dark 6/40, carpet 0/31. Every scene samples several knobs, so the
buckets are confounded. Treat them as leads, not causes.

## Tests

`tests/test_simbench_worlds.py`: 15 tests, all pass. They cover the table's source classes; glass returning head-on
and passing at grazing; mirror ghosts; dark dropout; depth holes and scale; severity direction; floor regions;
determinism of every source; floor features not being footprints; narrowing → refuse; and a real MuJoCo cast through
glass and off a mirror.

Other checks:
- lint ok; import edges ok
- quick_test: 806 passed, 1 failed (`test_nudge` timing on the loaded Mac; it passes alone, 19/19)

## Open issues / proposals (not done)

- **Doorway task is mostly `skipped: no free approach`** on the new worlds: corridors are too narrow for its 1.6 m
  perpendicular run-up, and door clutter blocks it. sim2-infra should let the approach run along the corridor.
- **Refuse grading**: a station behind a gap under 0.72 m is `unseen` at home, so the refusal is never exercised.
  The runner should grade `expect=refuse` as success = refused with no contact.
- **Nav proposals** (for sim2-ownnav):
  - treat a near-normal LiDAR return with nothing behind it in the next sweeps as a possible glass plane and keep it
    in memory;
  - accumulate the watch over 0.3-0.5 s for thin legs;
  - have the floor watch carry low boxes the LiDAR drops.
- Not modelled:
  - object roll/pitch (a leaning board is stair-stepped slabs)
  - head extrinsic tilt
  - mirror depth is a range scale, not a rendered mirror
  - the robot body is a prism up to 1.75 m
- All floor/wheel numbers and most material numbers are **guess** until the materials walk on the next robot day
  (glass door, mirror, black bin and legs, glossy tile, carpet, rug lip, wall cabinet; reflectivity byte on).
