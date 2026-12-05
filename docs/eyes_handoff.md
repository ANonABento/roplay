# Eyes → arm handoff (2026-12-01)

The eyes (A2) now replace the tape-measured scene file. Nothing in `pick_place.py`, `see_table.py` or
`talk_table` was touched.

## Use it
```
E=~/.venvs/roplay-eyes/bin/python          # Mac venv: SAM 3 (MLX) + Gemma 4 26B-A4B (mlx-vlm)
$E scripts/eyes_scene.py --grab "the cup" --push
# Thor: python -m roplay.runtime.g2.pick_place /data/roplay/eyes/<stamp>/scene.yaml <obj_id> [--real]
```
- `--grab` runs `capture_view.py` on the Thor (read-only), pulls the head frame, runs the eyes and `find(phrase)`.
- It writes `out/eyes/<stamp>/`: `scene.yaml` (same `TabletopMeas` format as yours), `marked.png`, and the saved look (frames, masks, `look.json`).
- `--push` copies `scene.yaml` to the Thor.
- **Item physics (12-03):** each item's `mass` / `friction` now come with `mass_std`, `friction_std`,
  `pose_std` ([xy m, yaw rad], 1 sigma) and `physics_source` + `physics_note` (also in `result.json`
  `physics` and the `physics obj_N ...` log lines). `roplay/perception/eyes/physics.py`, numbers in
  `configs/library/objects/` (the object library, docs/library.md), first tier that answers:
  1. `catalogue`: a name (detector label, the person's phrase for the item they named, the VLM's name)
     matches an everyday kind (can / tin / soda -> can; cube / block -> cube; "cup" is a paper cup or
     a soda cup by size). Can't-tell-by-eye kinds carry a range (a can: 15 g empty .. 385 g full;
     "empty" / "full" or the VLM's hollow_or_liquid picks an end).
  2. `vlm`: no kind matched, but the VLM gave material_class (-> friction from the config's table,
     never a raw mu), estimated_mass_kg, hollow_or_liquid: from `choose`'s "seen" if it ran, else one
     small call about the chosen item only (`vlm.physics_for_chosen`, its crop; time logged as
     `VLM physics for obj_N ... in X s` and in result.json `vlm_physics`). `ROPLAY_VLM_PHYSICS=0` turns both off.
  3. `default`: 150 kg/m3 x fitted volume (20-600 g), wide spread.
  Old scene files (no new fields) load as before and are taken as exact. `tabletop.sample_meas(meas, rng)`
  draws one world from the spreads, for a multi-sample rehearsal (not wired in yet).
- **The single rehearsal fails safe:** `tabletop.to_scene` (the gate rehearsal, pick_place, and RealG2's
  mirror, which RehearsedSkills rehearses from) builds banded items at the heavy end of mass (mean + 1
  std) and the slippery end of friction (mean - 1 std, floor 0.2): `conservative_meas`, logged, and
  printed by pick_place (`[physics] fail-safe ...`) and eyes_scene. scene.yaml keeps the mean and std.
  `to_scene(meas, fail_safe=False)` builds the means. Tape scenes (no bands) build as before.
- **Scoring the priors:** `configs/library/objects/` (the object library, docs/library.md) is what robot code reads; `configs/venues/props.yaml`
  stays the answer key. `eyes.twin.score_priors_on_props()` scores the priors against it, and each
  twin_eyes trial reports whether the chosen item's band covered the twin's true mass / friction (+-2 std).
- Exit code 2 means a tie or nothing found: ask the person, don't pick.
- A saved look works too: `$E scripts/eyes_scene.py data/robot/a1/live2 "the red can"`.

## Results
- **Live frame (two cups, purple bin):**
  - "the red can" returns nothing (right: there isn't one);
  - "the cup" returns obj_3, and the rehearsal passed (pick, bin);
  - the other cup is refused: no clean path, nothing moved.
- **Your measured scenes (`a1/live*`) in the twin:**
  - right item 11/11, centre within 2–3.5 mm;
  - end to end passes wherever the tape scene passes.
- **Naming (30 real frames, 183 phrases):** SAM 3 alone 93; SAM 3 then Gemma when SAM 3 finds nothing **115**.
  - Weak: socks, pipe vs car part, and things that aren't there (Gemma picks something nearby).

## For you
1. **Not yet run for real:** a real pick from an eyes scene. Rehearse on the Thor at live joints first.
2. **Wire the eyes into `talk_table --real` / `table_job`:** look → `scene.yaml` instead of a fixed file.
   - Use `save_look` + `add_result` (`roplay/perception/eyes/record.py`) so every attempt is kept as data.
3. **Look pose:** head pitch 0.45 rad (`eyes/twin.py: LOOK_HEAD_PITCH`) sees the table's near edge in the twin.
   - At the current pose the edge is hidden, so the hand-over falls back to the chassis front (more table, never less).
   - Not tried on the robot yet.
4. **Flakes found in the twin:**
   - the move home can land on another arm shape over mm-level scene differences (seed 3);
   - the `live11` truth rehearsal passed once and failed once with nothing changed.
5. **Scene format:** odd shapes go in as boxes, too big rather than too small. Mesh/points items need your agreement first.

Details: `docs/vision_plan.md` (steps 3–5). The eyes code is `roplay/perception/eyes/`.
Tests: `tests/test_eyes_*.py`, 36 pass in the eyes venv.
