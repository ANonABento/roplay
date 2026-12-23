# Run 8: the fingertips' V, and how the twin models it

## What we know (12-08)

- Closing on the real 25 mm handle with a 15 mm command stalled at gripper angle **-0.120 rad**, effort 22.5.
  Only the fingertip ends touched the handle.
- The 150 mm/rad rule gives ~18 mm at -0.120 rad.
- The twin's official OmniPicker meshes at -0.120 rad (`scripts/analysis/vtip_gap.py`, convex pad hulls of
  `gripper_r_{inner,outer}_link4`, gap across the fingers at each depth behind the tip end):

  | depth behind the tip end (mm) | 0 | 5 | 10 | 15 | 17.5 | 20 | 25 | 30 |
  |---|---|---|---|---|---|---|---|---|
  | gap (mm) | 20.2 | 19.1 | 18.1 | 17.3 | 17.0 | 17.2 | 21.8 | 25.2 |

  - In the twin the pads are close to parallel: the narrowest point (17 mm) is 17.5 mm behind the tip end.
    The rigid twin could not reach -0.120 rad on a 25 mm handle at all. It would stall near -0.17 rad.
  - Each finger's distal link (`link4`) turns about its joint 43 mm behind the tip end (z 105.5 mm against the
    tip's 148.3 mm in the gripper's base frame). The finger is ~22 mm wide at the tip.
- The wrist photo (`grip1_right_wrist_color.jpg`, the right wrist camera looking along the fingers) shows each
  pad touching the handle at the far end (the tip) and a dark gap between the pad and the handle nearer the camera
  (toward the palm). The view is along the fingers, so the gap's depth is foreshortened and can't be measured
  from the image.

## The estimate

- The stall says the drive went ~7 mm further than a rigid parallel finger allows (25 mm handle against 18 mm by
  the rule). That is ~3.5 mm a side, taken up by the fingers turning tips-in (linkage play + compliance under the
  stall's torque) about their distal joint 43 mm back: atan(3.5 / 43) = **4.7 deg** a side.
- The photo is consistent with that: a gap of 2-3 mm at the pad's back end over a ~25 mm pad is 5-7 deg.
- **Model: V half-angle 5 deg, plausible 3-8 deg. Confidence: low to medium.** Neither source measures the angle
  directly. A feeler gauge at the pad's back end, with the handle gripped, would settle it (gap / pad length).

## How the slip model uses it (`roplay/rally/grip_slip.py`, `--grip-contact vtip`)

Each finger touches the handle along a short line across its end edge (`TIP_LINE_M` 20 mm effective of the
~22 mm finger), not a flat pad:

| axis (tool frame) | run 7 (flat pads) | run 8 V tips |
|---|---|---|
| y, the pads' normal | friction 2 mu_t N, mu_t 3 mm: 0.150 N*m | friction, a line contact's torsion 2 x mu N b / 4 = **0.106 N*m** (mu_t 2.1 mm) |
| handle axis | seated (1.5 deg compliance) | seated (unchanged: a flat face between two lines) |
| third axis (perpendicular to both) | seated, N L / 3 = 0.21 N*m inside 1.5 deg | the handle pivots about the two tip lines: friction mu N d (0.27-0.28 N*m) inside **+-5 deg of free play**, then it meets the fingers further back; nothing re-centres it |

- In grip A (pads on the thin edges) the third axis is the blade's in-plane axis (the face normal). The weak
  friction axis y is the face's flap axis.
- In grip B (pads on the flat faces) the third axis is the face's flap axis: hits flap the blade inside the
  V's play before the fingers hold it. The weak friction axis y is the blade's in-plane spin (gravity).

Assumed (unchanged from run 7): squeeze 25 N, pad mu 0.425, TPU on the pads' rubber mu 0.85.
