# Shapes of measured bodies: what limits a pick (2026-12-09, branch asset-shapes)

Question: measured items are built as a box or a cylinder and fail the planner's pick gate. Would a better shape
pass?

Method: the gate's own code (`roplay.factory.planner.gate.evaluate`: the planner's pick skill through the registry,
torso on, every arm, judged on the twin's state) on one body at a time, as the only kind on stationary tables, seeds
1000-1029, the first item of each table: 30 cases a body (`scripts/factory/asset_shape_gate.py`). The ceiling is the
dataset's own mesh as a collision body: convex parts from CoACD (threshold 0.03, at most 24 parts, the settings of
the repo's `ycb_mug`). The baseline is the box the sim build makes, at the truth size, so only the shape differs.
Truth meshes: HOT3D object models (Hugging Face `bop-benchmark/hot3d`, `object_models/`) and YCB `google_16k`
(ycb-benchmarks), downloaded for this round to `~/roplay_data/object_models/` (not in the repo).

Twin only. Case folders: `~/roplay_data/factory/shape_gate_1209/<item>/<variant>/` (report.json, cases.jsonl,
summary.json).

## Results

Successes / counted cases. "Truth mesh" and "box" have the same size; the planner is the same in every row.

| item (source, truth size mm) | truth mesh | box of the truth size | other bodies |
|---|---|---|---|
| white mug (HOT3D, 107 x 91 x 90) | 2/30 | 0/30 | box of the video size 106 x 94 x 82: 0/30 |
| whiteboard marker (HOT3D, 121 x 18 x 18), lying | 0/30 | 0/30 | the truth mesh standing on its end, as the dataset stands it: **18/30** |
| power drill (YCB, 187 x 184 x 57) | 0/4 | 0/9 | (it fits on few tables: 4 and 9 cases only) |
| mouse (HOT3D, 110 x 70 x 42) | 0/30 | 1/30 | |
| dvd remote (HOT3D, 164 x 36 x 25) | 0/30 | 0/30 | |
| banana (YCB, 198 x 69 x 36) | 0/30 | 7/30 | the truth mesh squared up with its footprint (below): 0/30 |
| whiteboard eraser (HOT3D, 146 x 64 x 37) | 0/30 | 1/30 | |
| white toy (Ray-Ban clip, no truth; video size 70 x 68 x 46) | | | box of the video size: **17/30**; the TRELLIS mesh made from its crops on 12-08, scaled to the video size: 0/30 |

Every case that did not succeed was refused before anything moved, with one exception (banana box, seed 1013: the
rehearsal passed, the run did not hold it; a failure after moving). No safety stops.

## Why each one fails

The rehearsal's own reason, per body (cases):

| body | slipped at lift | out of reach for every grip | no grip has a clear approach | no grip fits the fingers | the bin out of reach with it held | too wide | other |
|---|---|---|---|---|---|---|---|
| mug, truth mesh | 17 | | 2 | 1 | 4 | | 4 (the rehearsal's own safety check 2, grasp point not reached 1, no grip 1) |
| mug, box (truth size) | 16 | | 9 | 3 | 1 | | 1 |
| mug, box (video size) | 20 | | 3 | 6 | 1 | | |
| marker lying, truth mesh | | 29 | 1 | | | | |
| marker lying, box | | 29 | 1 | | | | |
| marker standing, truth mesh | | | 2 | | 8 | | 2 |
| drill, truth mesh / box | | | | | | 4 / 9 | |
| mouse, truth mesh | 8 | 6 | 7 | | 9 | | |
| mouse, box | 8 | 2 | 13 | | 5 | | 1 |
| remote, truth mesh | | 23 | 6 | | 1 | | |
| remote, box | | 22 | 5 | | 3 | | |
| banana, truth mesh | | | 9 | | 3 | 18 | |
| banana, box | 2 | 3 | 6 | | 9 | | 3 (touched the bin 2, failed after moving 1) |
| banana, truth mesh squared up | 5 | 6 | 6 | | 12 | | 1 |
| eraser, truth mesh | 6 | 5 | 9 | | 10 | | |
| eraser, box | 2 | 12 | 7 | | 7 | | 1 |
| white toy, box | 2 | 4 | | | 5 | | 2 |
| white toy, TRELLIS mesh | 13 | 6 | | | 9 | | 2 |

- **Mug: the grip, not the shape and not the weight.** 16-20 of 30 find a grip and lose the mug at the lift, with
  the real mesh as with the box. The mug is 91-107 mm across against 108 mm of usable opening. A check at a third of
  the mass (the truth mesh at 0.12 kg instead of the library's 0.36 kg + 0.12, 13 rehearsals on seeds 1000-1012,
  one process): 1 passes and 4 slip, against 1 and 5 at the library's mass on the same seeds. A mug is held by its
  rim or its handle; the planner makes side and top pinches of the bounding box and has no such grip.
- **Marker and remote lying: too low.** 29 of 30 and 22-23 of 30 are "out of reach for every grip, move ~1 cm
  closer" at every distance, the same with the mesh and the box. The items are 18 and 25 mm high; the earlier note
  (skill_factory_runner.md) has the fingertips 16 mm below the grip point, which puts them in the table for
  anything this low. The banana box at 36 mm gets top grips (7/30). The limit was not looked for more finely than
  that (25 mm: none, 36 mm: some).
- **The same marker standing is picked 18/30.** What decides it is how the item rests, not how finely it is shaped.
  The Ray-Ban marker's own pose is not estimated; in the one crop looked at it lies.
- **Drill, and the banana as a mesh: the planner takes a mesh item as its bounding box.** `SimSkills.perceive`
  reports a mesh item's extents with shape "unknown", and the planner plans box grips on them. The drill's box is
  187 x 184 mm: too wide, though its handle is not. The YCB banana lies at an angle in its file, so its box was
  109 x 178 mm: too wide in 18 of 30, where the tight box (69 mm across) is picked 7 times. A mesh body is now
  squared up with its footprint before it is split (`body.squared_up`). Re-run that way its box is 198 x 69 mm and nothing is too wide, but it is still 0/30 (5
  slip on the curved body, 12 cannot reach the bin with it held) against the box's 7/30.
- **Mouse: slips (8 of 30, mesh and box alike) or is not reached.** It has no catalogue entry, so its physics
  are the library's default band, rehearsed at the heavy and slippery end (0.10 kg + 0.12; friction 0.6 less its
  spread of 0.25, down to the fail-safe floor). Whether it would hold at its real mass and friction was not tried.
- **The generated mesh is worse than the box.** The white toy's TRELLIS mesh (4 views, made on 12-08) has sides
  466 x 547 x 178 in its own units: 2.0 x flatter than the measured 70 x 68 x 46. Scaled to the measured size it
  slips 13 times where the box slips twice, and tips on one of two check tables. (The shape step now declines a
  mesh that needs more than 1.5 x uneven scaling; this run overrode that to see what it would do. The run put the
  mesh's shortest side up; a mesh of unknown up is now put in its likeliest resting pose, `body.at_rest`, which
  was not re-run at the gate.)

## Reading

1. **For these items the limit is the planner and the gripper, not the asset.** On none of the seven items
   with truth does the truth mesh do usefully better than the box (the mug's 2/30 against 0/30 is its best case;
   the banana is worse as a mesh). So steps 2 to 4 of the plan were not done: hollow / handled primitives, library matching and generated
   meshes all end as a collision shape the planner does not read.
2. A better shape can only pay once grips are made from the shape: a rim or handle pinch for a mug, the handle of
   a drill, a low pinch for a lying pen. That is planner work (out of this branch's scope: bodies, not grasps).
3. What the asset stage could add that the planner does use: how the item rests (standing or lying). The marker
   goes from 0/30 to 18/30 on that alone. Not built: it needs the item's axis against the support plane per frame.
4. The white toy passes the 50 % bar as today's box (17/30) when it is the only kind on the table; in the job it
   shared tables with the marker and was 16/41. It is limited by distance, like the twin's cube.

## Library matching, measured offline only

Not built as a provider (see 1). For the record, how often the right mesh would be found among the 54 meshes now
on this Mac (33 HOT3D + 21 YCB), from the stored clip estimates (`clip_rows.jsonl.gz`), nearest by the three sorted
sides (log ratio):

| | HOT3D clips (n 195) | DexYCB clips (n 325) | HOT3D onboarding (n 33) |
|---|---|---|---|
| sizes only: the right item first | 30 % | 26 % | 30 % |
| sizes only: the right item in the first three | 61 % | 50 % | 61 % |
| sizes only: first is the same kind of thing (shares a name word: mug, can, bottle) | 47 % | 38 % | 36 % |
| the kind known (a perfect label), sizes choose within it | 69 % | 73 % | 76 % |
| the same four with sizes from truth depth | 38 / 76 / 65 / 69 % | 54 / 77 / 58 / 90 % | 45 / 76 / 67 / 73 % |

Silhouettes were not used. 20 of the 54 meshes are alone in their kind, which is most of the "perfect label" row.

## What waits

- **TRELLIS with larger crops: not run.** The desktop was reachable again during this round, but the gate says a
  generated mesh does not help (white toy above), so nothing was launched there. Three meshes generated on 12-08
  (white toy, black marker, white cup; multi-view) were copied back to
  `~/roplay_data/generated_meshes/rayban_1208_trellis_mv/`; only the white toy's was run.
- **SAM 3D Objects: not attempted** (the access form).
- When a generator is to be tried again (the commands; the last three were not run in this round):

      # Mac: masked crops only (nothing but the item's pixels)
      python scripts/factory/asset_mesh_crops.py ~/roplay_data/asset_clips_rayban/TAKE --item "white toy" --out ~/roplay_data/mesh_crops/JOB/crops
      perl -e 'alarm 120; exec @ARGV' scp -r ~/roplay_data/mesh_crops/JOB rlwrld-us-01@100.88.216.90:roplay_agents/factory/shape_jobs/
      # desktop: check the GPU first, as its own step, then the guarded generator (waits while others use the GPU)
      nvidia-smi
      bash ~/roplay_agents/factory/bench/asset_gen_guarded.sh ~/roplay_agents/factory/shape_jobs/JOB     # -> JOB/trellis/<crop>/<crop>.obj
      # Mac: one mesh per item into a folder, named by the item, with its confidence; then the gate decides
      scp ...:roplay_agents/factory/shape_jobs/JOB/trellis/<crop>/<crop>.obj ~/roplay_data/generated_meshes/JOB/white_toy.obj
      echo '{"confidence": 0.6, "source": "trellis"}' > ~/roplay_data/generated_meshes/JOB/white_toy.json
      python scripts/factory/asset_shape_gate.py SPEC.json --out OUT --variants measured,mesh_file --measured
      # in a job: stage_options.sim_build.assets.shape = {"order": ["mesh_file", "primitive"], "mesh_file": {"dir": "~/roplay_data/generated_meshes/JOB"}}

  `asset_gen_guarded.sh` filters its log for the benchmark's sample names; the meshes are written either way.

## Not verified

- One table kind (stationary), one skill (pick), 30 cases a body: enough to tell 0/30 from 17/30, not 2/30 from 0/30.
- Mesh and box are not turned alike: a stationary table turns a box up to 0.6 rad either way (the generator's own)
  and a mesh item any way round (new in this branch: a mesh has no symmetry to rely on). For long items (banana,
  eraser, remote) part of a mesh-against-box gap can be the turn, not the shape; it cannot make a mesh look better.
- The runs were made in several lanes while the Mac was busy, with 3, 2 or 1 case processes (one process: without
  the sweep lock, the planner's own workers off). The planner is meant to give the same answers either way; that
  was not checked here by repeating a body.
- Each body was the only kind on its tables; the jobs' own tables mix kinds, so these numbers are not the jobs'.
- The mass check is 13 rehearsals, not gate cases. The low-item limit was read off four heights, not measured.
- The truth meshes' masses and frictions are the library's by name (catalogue entries for the mug, the marker
  as a pen, the banana, the toy; the default band for the mouse, the remote, the drill, the eraser), not the
  datasets'.
- Nothing was run on a job end to end with a mesh body beyond the sim-build stage test (a mesh file -> a mesh
  kind on stationary tables); the gate ran on bodies directly.
- CoACD parts were not looked at by eye.
