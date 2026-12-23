# Detection → 3-D → twin (real2sim): landscape and plan

Research only, 2026-12-05. Scope: how a look at the table becomes the MuJoCo scene that each pick is
rehearsed in, and what to change after the 12-05 robot day. The licences marked "verify" were taken
from secondary sources.

## 1. What we have

- **Eyes → items** (`roplay/perception/eyes/objects.py`). SAM-3 masks are lifted to the depth cloud and
  `fit_shape` picks one of three shapes. **cylinder** is chosen for round top faces and **box** for
  rectangular tops (yaw from the trimmed top-face rectangle). Both must pass `FIT_RMS` 4 mm. Anything
  else is **points**: the cloud's bbox extruded down to the surface ("too big, never too small").
  `to_tabletop` turns `points` into a box and attaches `pose_std` (xy, yaw) from fit rms, occlusion
  and flatness. `hollow()` detects a container from above.
- **Scene** (`roplay/sim/tabletop.py`, `scene.py`). `TabletopMeas` → `Scene`, with the table as a
  plane, the bin as **5 axis-aligned boxes** (floor + 4 vertical walls, 8 mm thick), and items as
  free bodies with condim 4 and solref 0.004. The `mesh` item shape already exists
  (`sim/mesh_items.py`, used for the can's tapered neck). `resolve_overlaps` pulls the bin's box face
  back off any item fitted into it. `conservative_meas` rehearses each item at its heavy and
  slippery end (mass +1σ, μ −1σ). `sample_meas` draws worlds from the bands, but no multi-sample
  rehearsal uses it yet.
- **Physics** (`eyes/physics.py`). Three tiers, tried in order: catalogue (object library), then a
  VLM guess (material + mass), then a default (150 kg/m³ × volume, μ 0.6 ± 0.25). Each gives a
  1-σ spread.
- **Keep-out** (`sim/keepout.py`). Space nobody has looked at is a 2 cm distance grid, checked by the
  rehearsal rather than modelled as geometry.
- **Grip contact** (`sim/g2_model.py`). Pads have μ 1.5 and priority 0, so MuJoCo takes the
  **larger** of the pad and item friction. The item's own (or fail-safe) μ therefore **never reaches
  the hold**; `grip_friction_note` says so in the log. The solver uses an elliptic cone, impratio 10
  and noslip 10.

### What went wrong on 12-05 and where it sits

| failure | layer |
|---|---|
| The tub tapers but the bin is a vertical box. A cube fitted 3 cm "inside" the wall made the twin shoot it out; `resolve_overlaps` is the patch | container model |
| Items are boxes, cylinders or extruded bboxes | item shape |
| Mass and μ are guessed (default tier for `obj_6`: μ 0.6 ± 0.25) | physics prior |
| The twin said a grip holds that slipped for real. `a3/grips.jsonl` obj_2: side grip, gap 67.9 mm on a 70.7 mm box, slipped. obj_3: held | contact model + pose/size error; the item band can't reach the grip |

## 2. Candidates

| name | does | licence | maturity | speed / Thor fit | link |
|---|---|---|---|---|---|
| **Superquadric fit** (EMS-style or LM on the partial cloud, with mirror completion) | 11 parameters (size, roundness ε1/ε2, pose) generalise box and cylinder; mirror symmetry fills the back | own code | classic (2017 PR2 work; 2025 learned version: 92 % over 189 picks) | ms on CPU: **runs on the Thor** | [1710.02121](https://arxiv.org/abs/1710.02121), [2503.02387](https://arxiv.org/abs/2503.02387), [SuperGrasp 2603.29254](https://arxiv.org/abs/2603.29254) |
| **SAM 3D Objects** | one image + mask → posed textured mesh, occlusion-aware, multi-object layout | SAM License (verify commercial terms; gated on HF) | Nov 2025, widely used | ~31 s per object by module profile; Fast-SAM3D gives up to 2.67× (scene 462 s → 230 s). **5090 or idle Thor, cached per item; not per pick** | [blog](https://ai.meta.com/blog/sam-3d/), [2511.16624](https://arxiv.org/abs/2511.16624), [Fast-SAM3D 2602.05293](https://arxiv.org/abs/2602.05293) |
| **TRELLIS.2** (4B) | image → 3-D mesh, high quality | **MIT** (nvdiffrast has its own licence; default background remover is non-commercial, so feed it a SAM-3 cutout) | 2025-26 | seconds to tens of seconds on a 24 GB card | [HF](https://huggingface.co/microsoft/trellis.2-4b) |
| Hunyuan3D 2.1 | image → mesh | Tencent community licence, **excludes EU, UK and South Korea**: likely unusable for RLWRLD | mature | similar | [HF](https://huggingface.co/tencent/Hunyuan3D-2.1) |
| InstantMesh / SF3D / ZeroShape | fast single-object meshes | various | benchmarked | SF3D ~0.5 s, ZeroShape ~1 s (A6000) | [2505.17966](https://arxiv.org/abs/2505.17966) |
| **FoundationPose** (+ Any6D) | 6-DoF pose and tracking of a mesh; Any6D adds model-free from one RGB-D anchor | NVlabs code: NVIDIA Source Code Licence (non-commercial). Isaac/TAO model: NGC commercial terms (verify) | very mature (BOP leader) | Jetson Orin FP16: 4.7 pose estimates/s, 46 tracking/s. **Thor: fine** | [NGC](https://catalog.ngc.nvidia.com/orgs/nvidia/tao/models/foundationpose), [Isaac ROS](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_pose_estimation/isaac_ros_foundationpose/index.html), [Any6D 2503.18673](https://arxiv.org/abs/2503.18673) |
| Shape completion (diffusion, clutter) | single-view depth → full shape; +23 % grasp success over no completion | code (verify) | Dec 2025 research | GPU, sub-second class | [2512.16449](https://arxiv.org/abs/2512.16449), [PCF-Grasp 2504.16320](https://arxiv.org/abs/2504.16320) |
| **CoACD** (V-HACD as fallback) | mesh → convex parts MuJoCo can collide | MIT (verify); V-HACD BSD | mature; **we already use it for the pads** (`sim/calib/pads.py`) | 1–30 s per mesh on CPU; cache it | [CoACD](https://github.com/SarahWeiii/CoACD) |
| MuJoCo SDF / mesh plugins | non-convex collision without decomposition | Apache-2.0 | in MuJoCo 3.x | slower contacts; fine for a static bin | [docs](https://mujoco.readthedocs.io/en/stable/programming/extension.html) |
| **Scalable Real2Sim** (Pfaff, Tedrake) | robot picks an item and turns it in front of a camera → visual mesh, collision mesh and **inertia from joint torques** | code on the project page | 2025 | minutes per object | [2503.00370](https://arxiv.org/abs/2503.00370) |
| ACDC / SimFoundry | detect → retrieve the nearest asset ("cousin") → assemble a plausible scene; SimFoundry adds articulated objects | ACDC code public | CoRL 2025 / 2026 | offline | [ACDC](https://digital-cousins.github.io), [SimFoundry 2606.28276](https://huggingface.co/papers/2606.28276) |
| SyncTwin | VGGT asset library + live state sync for collision-aware planning (Isaac) | ? | 2026 preprint | "fast" (no numbers) | [2601.09920](https://arxiv.org/abs/2601.09920) |
| 3DGS + mesh, MJX-differentiable | appearance splats with physics meshes, parameters tuned through MJX | ? | 2025 | offline, GPU | [2506.04120](https://arxiv.org/abs/2506.04120) |
| Single-RGB-D physics-constrained scene | contact graph + stability check of the reconstructed layout | ? | 2026 | offline | [2602.12633](https://arxiv.org/abs/2602.12633) |
| Mass from image (geometry × VLM density); PhysQuantAgent; PhysVGGT | mass (and per-pixel μ) from one image | research | 2026; **VLM-only mass is unreliable** (PhysQuantAgent's own finding) | GPU | [2601.20303](https://arxiv.org/abs/2601.20303), [2603.16958](https://arxiv.org/abs/2603.16958), [2609.18920](https://arxiv.org/abs/2609.18920) |
| ASID / SPI-Active | active system ID: pick exploratory actions that make mass and μ identifiable from one or a few episodes | code public (ASID) | ICLR 2024 / 2025 | offline sim sweeps | [2404.12308](https://arxiv.org/abs/2404.12308), [2505.14266](https://arxiv.org/abs/2505.14266) |
| Deformables: MuJoCo flex, DiffCloud, Bayesian real2sim | cloth and bags; parameters fitted to point clouds | Apache / research | bag simulation is still unreliable (2026 bag work learns dynamics from real clouds instead) | slow | [2310.09543](https://arxiv.org/abs/2310.09543), [2204.03139](https://arxiv.org/abs/2204.03139), [2112.05068](https://arxiv.org/abs/2112.05068) |

**The key benchmark** is "Is single-view mesh reconstruction ready for robotics?"
([2505.17966](https://arxiv.org/abs/2505.17966)). It tested 13 models, including TRELLIS.2 and SAM 3D:

- Its verdict is **not yet**. Median Chamfer error is about 5 mm on YCB-V, but only about half of the
  grasps planned on a reconstruction transfer to the true mesh.
- **Most meshes collide with their neighbours or have no stable pose** near the observed one.
- Scene-level models (SAM 3D, MIDI) hold up under occlusion (within about 10 % worse); single-object
  models get 40–105 % worse.
- No method rebuilds a scene in under 2 s.

So a generated mesh must be **anchored to our depth** and settle-checked, never trusted alone.

**Datasets / priors** (licences to verify before training on them):

| dataset | licence |
|---|---|
| YCB | CC BY 4.0 |
| Google Scanned Objects (1k+ household scans, best fit for our items) | CC BY 4.0 |
| OmniObject3D (6k, 190 classes, real scans) | CC BY 4.0 |
| Objaverse-XL | ODC-By overall, **per-object licences**; 72k CC-BY Sketchfab subset |
| PartNet-Mobility (articulated) | SAPIEN terms, research/non-commercial |
| ACRONYM | grasps CC BY-NC; meshes are ShapeNet (non-commercial) |

For a commercial demo, GSO, YCB and OmniObject3D are the clean set. Objaverse-XL is usable only
through its CC-BY subset.

## 3. Ranked recommendations (tied to 12-05)

1. **Model the container as a tapered tub, not a box** (fixes the shoot-out; no ML).
   - Add `BinMeas.shape="tub"` with the top rim (from depth: the hollow region's outer outline), the
     bottom footprint and the wall slope. Get the slope from depth points on the visible inner walls,
     or from rim − floor footprint when the floor is visible.
   - Build it as 4 slanted thin boxes plus the floor (each still convex), or as one CoACD-decomposed
     mesh.
   - `resolve_overlaps` then becomes a check that should rarely fire. Keep it as a guard and log
     every time it does.
   - Cheapest, highest value. Also needed for demo 2's trays and shelves.
2. **Superquadric tier between the primitives and `points`.** Fit an SQ with mirror completion about
   the view-facing plane to every item that fails box or cylinder at `FIT_RMS`.
   - Emit it as a mesh item (sample the surface → convex hull, or CoACD for ε > 1).
   - Keep the "never too small" rule: union with the extruded visible cloud below the top face.
   - CPU only, runs on the Thor per look, removes most extruded bboxes. Feed the SQ fit's residual
     into `pose_std`.
3. **Per-item mesh cache (offline / idle tier).** When an item is first named, queue a SAM-3 cutout
   for mesh generation.
   - Generator: TRELLIS.2 (MIT), or SAM 3D Objects if the SAM licence clears. Run it on the 5090, or
     on the idle Thor per the Thor-as-compute rules.
   - Scale and register it to our depth: ICP on the visible cloud, then FoundationPose (Isaac/TAO
     weights) for pose and tracking.
   - **Accept** it only if (a) visible-surface rms is under 4 mm, (b) it doesn't penetrate the table
     or neighbours, and (c) it settles in MuJoCo within 1 cm / 5° of the seen pose. This answers the
     2505.17966 failure modes. Otherwise fall back to the SQ.
   - Key the cache by name plus an embedding, so the next look reuses it via FoundationPose alone.
     This matches the "cache, don't regenerate per pick" constraint from the Fast-SAM3D timings.
4. **Make item physics reach the grip, then learn it from outcomes.** The twin-held / real-slipped
   failure is mostly Track C contact, but the detection side can help in three ways:
   - (a) Give the pads `priority 1`, with μ from a (pad × material) table, and generate explicit
     `<pair>` friction per item. This lets `conservative_meas`' slippery end actually reach the hold.
   - (b) **Weigh in hand.** We already have identified arm dynamics, so after the lift the joint-torque
     residual gives mass, as Scalable Real2Sim does. Write it back as `physics_source="measured"`
     for that kind.
   - (c) Turn `grips.jsonl` into a Bayesian update of μ (and pad compliance) per material class:
     each held/slipped outcome is a likelihood from the twin rerun at that grasp (ASID-style, but
     passive).
   - Keep the VLM only as a prior (VLM mass alone is unreliable per 2603.16958). Run the multi-sample
     rehearsal from `sample_meas` (N≈8) instead of the single fail-safe world.
5. **Deformables (`sock_0` was tried).** Don't simulate the sock for the hold. Model it as a soft,
   low compound blob (SQ, low height, high μ, low mass), and gate success on the real gripper's width
   reading. Bag and cloth real2sim stays research; revisit for laundry with MuJoCo flex + DiffCloud.
6. **Later: digital cousins.** Retrieve the nearest GSO/YCB asset by name and shape (ACDC-style) as a
   prior mesh when generation is unavailable. Use SimFoundry or PartNet-Mobility for drawers in
   demo 2.

## 4. Integration sketch (swappable)

```python
class ShapeSource(Protocol):           # roplay/perception/eyes/shapes.py (new)
    name: str                          # "primitive" | "superquadric" | "mesh_cache" | "cousin"
    def propose(self, obj: SeenObject, view: SceneView) -> Optional[ShapeProposal]: ...
@dataclass
class ShapeProposal:
    kind: Literal["box","cylinder","mesh","tub"]; dims: list; pose: Pose3; mesh_path: Optional[str]
    collision: Literal["primitive","hull","coacd"]; fit_rms: float; pose_std: tuple; source: str
```

- `to_tabletop` asks the sources in a configured order (`configs/eyes.yaml: shape_sources:
  [mesh_cache, primitive, superquadric, points]`). It takes the first proposal that passes a
  **shared acceptance gate**: visible-surface rms, no penetration, and a settle test in a 0.3 s
  MuJoCo drop.
- `ItemMeas` gains `mesh`, `collision` and `shape_source`. `ItemMeas.shape` already maps onto
  `Item.shape="mesh"`.
- `BinMeas` gains `shape: box|tub`, `bottom_size` and `wall_slope`.
- A `PhysicsSource` protocol fronts the same idea for physics: `catalogue → measured(kind) → vlm →
  default`.
- Everything is logged in `scene.yaml` (`shape_source`, `physics_source`), so any look can be
  replayed with another source.

## 5. Offline eval plan (no robot)

Data in `~/roplay_data/thor_1205/roplay`:

| data | contents |
|---|---|
| `eyes/*/` (53 looks) | head RGB + depth, wrist colour, masks, look.json, scene.yaml |
| `a4/*live_real.json` (13 live runs) | scene file, rehearsals, holds, labels |
| `a3/grips.jsonl` | real held/slipped per grasp; **only 2 rows**: grow it |
| `a1/*.{json,gate,traj}` | per-item rehearsal + trajectory |

1. **Geometry** (per look, per source):
   - visible-surface rms;
   - penetration with the table, the bin and neighbours (target 0);
   - settle drift (< 1 cm / 5°);
   - bin check: rim-to-wall residual of box vs tub on bin-wall points.
   - Hand-label true dims for the recurring items (white cube 7 cm, can) once with a ruler.
   - Pass: no item-bin overlap left for `resolve_overlaps` on the 12-05 looks.
2. **Cross-view consistency.** For the same items across consecutive looks, measure the spread of
   pose and dims per source, and compare it with the `pose_std` each source claims (calibration).
3. **Outcome agreement** (the Track C metric, extended to the scene):
   - Re-rehearse every real attempt in the a4/a1 logs with each shape/physics source at its logged
     grasp (`grasp_rel_item`, `approach_base`, `gap_m`).
   - Report twin-vs-real agreement on held/slipped/pushed and the multi-sample success fraction vs
     the real outcome (Brier score).
   - Target ≥ 90 % agreement (roadmap Track C). With n ≈ 15 real outcomes, report Wilson intervals
     and treat the result as a smoke test until the robot day adds more rows.
4. **Cost**: wall time per source on the Thor (primitive, SQ, FoundationPose re-registration) and on
   the 5090 (mesh generation). A per-look budget of ≤ 2 s on the Thor excludes generation from the
   pick path.

## 6. RLWRLD `robot-assets/agibot_g2` vs our twin G2: concrete diff

Theirs is a vendor SolidWorks **G2-V2.0** URDF drop (2026-07), converted in-house. Ours is the
public genie_sim `crs` xacro plus our profile and calibrations.

| aspect | RLWRLD part | ours | take? |
|---|---|---|---|
| End effector | **none** (attach point `arm_*_end_link`; their configs mount DG-5F, XHand, Wuji…) | OmniPicker with vendor linkage, mimic equalities (solref 0.004), CAD-CoACD pad option | nothing to take for the gripper |
| Grip / contact physics | **no** pad friction, solimp, priority, condim; no `<option>` (MuJoCo defaults: pyramidal cone, impratio 1, no noslip) | pads μ 1.5/0.02/0.002, condim 4, solref 0.004; elliptic cone, impratio 10, noslip 10; grip torque 6 N·m, kp 100 | **ours is ahead**; their part tunes none of what failed on 12-05 |
| Arm kinematics | V2.0 arm; their notes say the upper arm is **0.332 m** vs **0.287 m** in genie_sim | genie_sim `crs`; **0.00 mm vs our robot's TF over 55 frames** | **don't swap**: our unit matches the 0.287 arm. This answers their open question "which arm revision" for our unit |
| Arm dynamics | vendor masses mirrored (total 176 kg; head_link3 17.9 kg); servos kp 3000/2000/600, kv 300/200/60, armature 0.5/0.5/0.1, damping 10/10/2 per joint group | identified link inertials (this unit), gravcomp on every body, kp from the impedance profile (400–200), arm D-term and Coulomb friction fitted to the 11-28 response, armature 0.05 | keep ours (measured). Their armature (10× ours) is worth a sensitivity check on the fast moves only |
| Torso | effort override 1200/800/400 N·m, kp 30000/30000/20000/5000/5000, kv 1000/1000/800/500/500 | kp 20000, kv 600, all torso joints | similar. Their stiffer kp/kv is worth a try if torso sag shows in crouch reaches (A3) |
| Head | kp 200/200/1000, effort 3/3/10 N·m, armature 0.05, damping 1 | kp 2000 default ("vendor gains not measured") | low value; head pose comes from measured joints |
| Self-collision | robot collides with itself; **15 explicit excludes** (base/wheels, neck stack, torso pitch/roll, wrist link5/link7) | robot geoms never collide with each other (contype 2 / conaffinity 1) | **worth taking**: their exclude list lets the twin flag arm-arm and arm-torso contact (bimanual, crouch) |
| Colliders | one convex hull per link; base and body_link1/2 clipped into 7–12 hulls; arm base 8 CoACD parts; torso colliders solref 0.004 | vendor hulls from genie_sim | their clipping recipe (no hull bridging the torso slot) matters only for torso folding; low value now |
| Base | 4 steer + 4 drive actuators (swerve) | planar x/y/yaw joints, visual wheels | not needed for demo 1 |

**Bottom line:** the RLWRLD part carries no gripper or contact tuning to borrow. The only physics
worth taking is the self-collision exclude set, and possibly the torso servo stiffness. Its
kinematics are a **different arm revision** from our unit.

## 7. Open questions

1. Does the SAM License (SAM 3D Objects) allow our commercial demo? If not, TRELLIS.2 (MIT) is the
   default generator.
2. FoundationPose weights: the Isaac/TAO model under NGC terms vs the NVlabs research weights. Which
   one can ship on the Thor?
3. How is time shared on the Thor? Can mesh generation (~30 s per item) run there idle without
   stealing from SAM 3 and the brain, or does it go to the 5090 over Tailscale?
4. Should the bin's taper be measured once (it's a fixed prop) and stored as a library container,
   or fitted per look? Per look generalises to trays and shelves in demo 2.
5. For the (pad × material) friction table: who measures the pad-on-cardboard, -plastic and
   -aluminium μ? This belongs to the Track C bench, one tilt test per material.
6. Is n = 2 grasp outcomes (plus the a4 holds) enough to start the Bayesian μ update? The grip log
   needs to grow on every real try, including the twin's predicted result.
