# Vendor teleop session 12-14 (robot 1): labels, squeeze finding, LeRobot conversion

On 12-14 a person drove robot 1 (G2, OmniPicker) with the vendor's Pico app, right arm only. The task was to pick
an item off the table and drop it into the grey bin. Items: a full red cola can, a half-empty blue can, a plastic
bottle with a green cap, a yellow pickleball and a rubik cube. Our read-only recorder saved 41 episodes. They make
**31 attempts**, and **21** of those are task attempts, converted to our LeRobot v2.1 layout.

- Labels: `~/roplay_data/teleop_vendor/session_1214/labels.json`
- Dataset: `~/roplay_data/teleop_vendor/session_1214_lerobot/` (21 episodes, 13,042 frames at 30 fps, 149 MB;
  the v2.1 check passes, parquet included)
- Converter: `scripts/teleop/vendor_to_lerobot.py`. Tests: `tests/test_vendor_teleop_1214.py`

## Setup

| piece | what |
|---|---|
| Headset link | The Pico is plugged into the robot by USB-C, which acts as an RNDIS network link. The vendor app talks to the robot's teleop stack over that link |
| Gripper | The GenieLink trigger maps to the OmniPicker position, -0.785 (open) to 0.0 (fully closed). It is proportional: operators close slowly, and the reading follows the trigger. Reading width = -angle x 0.150 m |
| Takeover / reset | The vendor app takes over the arm ("Takeover start detected, enabling control"). A takeover ends in one of two ways. **Reset**: "enable_takeover -> false: reset in progress"; the vendor sends the arm home. **Cut**: "VR jump detected ... (thresh=0.15) ... disabling takeover" or "VR raw hard-error"; control comes back 0.5-2.4 s later without the operator doing anything |
| Our recorder | `scripts/teleop/vendor_teleop_record.py` runs on the Thor and is read-only: it sends no commands. It writes one episode per vendor takeover, found from `teleop_main_node`'s log, with 1 s of pre-roll. Joints and the OmniPicker end states (position and effort) at 50 Hz; head and both wrist colour cameras at 10 Hz, 640 wide. A STOP file ends the session |

**From episodes to attempts.** A piece that ends in a jump or hard-error cut, followed by the next piece within 5 s,
is the same attempt, so the two are joined. A reset or the STOP file closes an attempt. That turns 41 episodes into
31 attempts, and 10 joins.

**Finding: the arm does not move in any piece that ends in a cut.** There are 11 cut pieces (10 jumps and 1 hard
error). In all of them the right arm's range is 0.00-0.31 rad, and 9 of the 11 read exactly 0. The gripper does go
from open to about -0.35 (50 mm, effort 0), which is the operator's resting trigger. In the 10 joined attempts, the
next piece starts at the same arm pose. So the vendor's cut-and-resume comes
before the arm starts to follow. A cut piece is the operator getting ready (setup, adjusting the headset, putting
items back by hand), and the attempt's motion is in the piece after it. Each label's `span_s` is therefore taken
from the last piece that moves.

## Labels (attempt level)

Each span is in seconds on the attempt's clock, which starts at its first joint row; gaps between pieces stay on
that clock. The hold is the longest grasp in the span: the gripper at least 15 mm in from open for at least 0.3 s,
with median effort of at least 3. The width is the median over the hold, the effort is the median, and the peak is
the right arm's fastest joint.

| attempt | episodes | label | item | span (s) | hold (s) | width (mm) | effort | peak (rad/s) |
|---|---|---|---|---|---|---|---|---|
| A01 | 1 | success | full red cola can | 0.5–30.8 | 16.7 | 68 | 22.5 | 1.57 |
| A02 | 2 | short | | | | | | 0.0 |
| A03 | 3, 4 | slip | full red cola can | 38.9–53.9 | 1.0 | 59 | 11.1 | 0.73 |
| A04 | 5, 6 | success | full red cola can | 18.5–51.5 | 17.3 | 63 | 22.5 | 1.55 |
| A05 | 7, 8 | idle | | | | | | 0.45 |
| A06 | 9 | success | full red cola can | 0.5–20.8 | 8.7 | 59 | 22.5 | 1.65 |
| A07 | 10, 11 | idle | | | | | | 0.37 |
| A08 | 12 | success | full red cola can | 0.0–27.3 | 10.6 | 61 | 22.5 | 2.46 |
| A09 | 13, 14 | idle | | | | | | 0.0 |
| A10 | 15 | short | | | | | | 1.88 |
| A11 | 16 | thrash | | | | | | 4.61 |
| A12 | 17 | thrash | | | | | | 4.15 |
| A13 | 18, 19 | crush | half-empty blue can | 40.1–69.0 | 2.9 | 27 (to 0.3) | 22.2 | 1.64 |
| A14 | 20 | slip (tip) | half-empty blue can | 0.5–8.7 | — | — | — | 0.93 |
| A15 | 21 | slip | half-empty blue can | 0.5–17.9 | 1.2 | 72 | 4.9 | 1.07 |
| A16 | 22 | slip | half-empty blue can | 0.5–15.2 | 1.1 | 57 | 8.0 | 0.96 |
| A17 | 23 | slip | half-empty blue can | 0.5–16.3 | 1.9 | 87 | 5.8 | 0.80 |
| A18 | 24 | slip | half-empty blue can | 0.6–26.6 | 4.3 | 80 | 9.8 | 0.97 |
| A19 | 25 | slip | half-empty blue can | 0.5–27.6 | 2.4 | 82 | 7.4 | 1.37 |
| A20 | 26 | crush | half-empty blue can | 0.5–21.5 | 1.7 | 5 (to 0) | 19.8 | 1.11 |
| A21 | 27 | short | | | | | | 3.96 |
| A22 | 28 | slip | half-empty blue can | 0.5–15.3 | 0.9 | 63 | 7.3 | 1.98 |
| A23 | 29 | slip | half-empty blue can | 0.5–15.6 | 3.8 | 84 | 8.7 | 0.66 |
| A24 | 30 | short | | | | | | 2.54 |
| A25 | 31 | slip | half-empty blue can | 0.5–13.9 | 2.0 | 79 | 4.8 | 0.60 |
| A26 | 32, 33 | success | yellow pickleball | 27.4–48.8 | 6.2 | 78 | 20.9 | 1.78 |
| A27 | 34, 35 | slip | bottle, green cap | 32.5–47.7 | 1.4 | 46 (to 24) | 6.9 | 1.23 |
| A28 | 36 | success | bottle, green cap | 0.5–21.2 | 8.2 | 61 | 22.4 | 0.79 |
| A29 | 37, 38 | slip | half-empty blue can | 20.9–47.5 | 3.0 | 83 | 9.8 | 0.81 |
| A30 | 39, 40 | success | rubik cube | 16.9–38.9 | 9.7 | 62 | 22.4 | 1.41 |
| A31 | 41 | idle | | | | | | 0.0 |

**Counts.**
- Task attempts (21): **success 7**, **slip 12**, **crush 2**.
  - Success: full can ×4, pickleball, bottle, cube.
  - Slip: half-empty can ×10, full can ×1, bottle ×1.
  - Crush: half-empty can ×2.
- Other attempts (10): idle 4, short 4, thrash 2. Setup appears only as the still first piece of A26, A27, A29
  and A30.

**Changes from the preliminary per-episode labels.**
- **A20 (ep 26) is a crush, not a slip.** The fingers closed to 0 mm at effort ~20, and the can popped upward out
  of the grip.
- **A03 (ep 3+4) is a slip of the full can**, not idle plus unknown. The fingers closed on an off-centre can,
  which squirted out sideways and fell on its side.
- **Ep 1** is a full-can success.
- **Eps 38 and 40**, from the unknown list, are a half-empty-can slip (A29) and a rubik-cube success (A30).
- **Ep 41 (123 s) is idle.** The right arm did not move at all: the wrist stayed over the bin with the cube in it.
  It holds no failed can tries, although the operator remembered the last episodes as mostly failed tries.
- **Ep 4 and ep 5** are halves of A03 and A04.

## The squeeze finding

| item | outcome | hold width | effort |
|---|---|---|---|
| full red cola can | held, 4 of 5 | 59–68 mm | ~22 (full trigger) |
| pickleball | held | 78 mm | ~21 |
| bottle | held | 61 mm | ~22 |
| rubik cube | held | 62 mm | ~22 |
| half-empty blue can, partial squeeze | slips or tips, 10 of 10 | 57–87 mm | **~5–10** (median of the hold) |
| half-empty blue can, full squeeze | crushes, 2 of 2 (to 0–0.3 mm), then drops or pops out | — | ~20–22 |

- **The effort reads the same whether the fingers close on an item or on nothing.** A full trigger close gives
  OmniPicker effort ~22 either way. A08 closed to 0 mm on nothing after its release and also read 22.
- **The rigid items held at full squeeze.** The full can, the ball, the bottle and the cube all stayed in the
  fingers at ~22.
- **The half-empty can has no setting that works.**
  - At a full squeeze its wall gives way: A13 crushed it to 0.3 mm and dropped it, and in A20 it popped out at
    0 mm.
  - At a partial squeeze (effort ~5–10, the trigger held part way) it slips or tips, every time. That happened in
    10 of 10 tries, and none of them lifted it to the bin.
  - So the working effort for this item lies between the ~6–9 where it slips and the ~22 where it crushes. The
    trigger gives an operator no fine control in that range.
- **The bottle is soft too.** In A27 it was squeezed to 24–46 mm and squirted out.
- **For our grasp code:**
  - Effort ~22 (full close) is right for rigid items.
  - Effort alone does not tell a hold from an empty close. Use the width with it: a full close reads near 0 mm.
  - A thin-walled item needs a force between ~10 and ~20. Neither the full close nor the partial trigger reached
    it today.

## Conversion (`vendor_to_lerobot.py`)

- **Episodes.** Only the task attempts are converted (success, slip and crush), each over its `span_s`. The joined
  pieces' gap is skipped, so no frame falls in a gap.
- **State.** `observation.state` is 21-d, the measured joint and gripper state. The layout is the one
  `roplay/learn/abw.py` / `scripts/learn/abw_to_lerobot.py` and `episodes/adapter.G2Adapter` use: left arm
  idx21–27, right arm idx61–67, grippers 0 open .. 1 closed (from -0.785 .. 0), waist idx01–05.
- **Action = the next measured state.** The vendor recording has **no commanded targets**, only measured state. Our
  intake's contract is `action[k] = commanded[k + 1]`, so the next measured state stands in for it. The last frame
  repeats itself. Because measured state lags the command, the action lags what the operator asked for.
- **Images.**
  - The cameras are 10 Hz and the dataset is 30 fps, so each frame is the nearest camera frame and repeats about
    3 times.
  - All three cameras are squashed to 192x320, RLDX-1.1's size.
- **Reuse.**
  - The converter writes a temporary `roplay_episodes/1` dataset with `episodes/dataset.EpisodeWriter`.
  - `episodes/lerobot21.convert(include_failed=True)` then turns it into v2.1 + `modality.json`.
  - Each episode's `label`, `item`, `attempt`, source `episodes`, `gaps_s`, `span_s`, `grasp`, `peak_*_rad_s`,
    `right_arm_over_cap_s`, `action_from` and `retimed: false` are added to `meta/episodes.jsonl` and
    `meta/roplay_source.json`.
- **Parquet.**
  - The Mac venv has no pyarrow, so the run used `--parquet stage`.
  - The tables were then finished with
    `uv run --no-project --with pyarrow --with numpy --with opencv-python-headless python scripts/factory/episodes_to_lerobot21.py --finish-parquet <out>`.
    That command also runs the v2.1 check, which passes.
- **Commands to rerun.**
  - `python scripts/teleop/vendor_to_lerobot.py <session> --attempts` prints the attempts and their measures.
  - `python scripts/teleop/vendor_to_lerobot.py <session> --parquet stage --overwrite` converts.

## Caveats

- **Speed over our cap, not retimed.**
  - Right-arm peaks in the converted episodes are 0.60–2.46 rad/s. Our cap is 0.3.
  - The arm spends roughly a third of a success attempt over the cap (A01: 10.7 s of 30).
  - Each episode's peak is in its metadata.
  - Our teleop intake would reject every one of these on speed. A policy trained on them would be clamped at run
    time and would no longer match its training data.
- **Head view.** The head camera was aimed too high for this table, so the right wrist camera is the useful view.
  All labels come from the wrist camera. The head video is kept so the layout matches the other datasets, but a
  policy trained on this set gets little from it.
- **Small, one-sided set.**
  - Seven successes over four items. The failures are mostly one item (the half-empty can).
  - One layout and one operator, so it is useful for grasp-force research and as a small v2.1 smoke dataset, not
    as a training set alone.
- **Measured state only.**
  - There are no command streams, so command lag can't be checked.
  - The effort is the OmniPicker end-state effort, as the GDK reports it, and flickers from sample to sample. Use
    medians.
- **Labels.** The labels were checked by eye on wrist-camera contact sheets, about 8–20 frames an attempt. Spans
  come from arm motion, padded 0.5 s.
- **Unverified.** The joint mapping is AgiBot World's positional one. Its open item, waist order and sign checked
  on a robot, is still open (`episodes/adapter.py`).
