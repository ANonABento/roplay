# Benchmarks and scorecard: how we develop from 12-12 on

**Why.** Until now we fixed one case at a time and only learned on the robot whether the system got better. On 12-12
that was the can's spread, the head pose, the table gap, the cube's reading and the grip squeeze, each a real fix and
none measured against the rest. Merging the eyes branch fixed the bottle and made one cube reading worse (55 to 65 mm);
the pick fixes gained two cube spots and lost two can spots. A change should be judged by a scorecard over many cases,
not by the case that prompted it.

**What went wrong in the process.**
1. **The twin is trusted, not measured.** "Passes in the twin" assumed the twin predicts the robot. It said the 12-12
   can held; the real can slipped. Nothing tracked how often the twin and the robot agree.
2. **No single scorecard.** Each part had its own test (`eyes_score`, `eyes_bench`, `stage_sweep`,
   `demo1_readiness`, `vid2sim/regress`, the grip grid), run by hand, on different data, rarely together.
3. **Robot time went on finding bugs, not on measuring.** A robot session should mostly produce scored, labelled
   tries.

## The three levels

| level | scores | ground truth | where, how long |
|---|---|---|---|
| **L1 eyes** | per item kind: found, named, shape, size (mm), position (mm); the table, the bin; look time | the printed-mat captures (`data/robot/capture_1211`: 60 looks, 168 phrases, positions from the mat), the 12-05 labelled looks, the 11-30 held-out naming set; later a public set (BOP or GraspNet-1Billion: real RGB-D with object poses / grasps) for breadth | Mac, minutes |
| **L2 plan + twin** | per item kind and table spot: a plan found, the rehearsal passes (pick, hold, in the bin), why not; plan time | real looks (L1's set) and the twin; the spot grid on the mat | Mac, under an hour |
| **L3 robot** | per try: picked, held, in the bin, time from the words to the bin, why not | a fixed protocol: the same items on the same mat spots, every try logged | robot sessions |

**The link between L2 and L3: twin-vs-robot agreement.** Every real try (185 logs on the Thor in `/data/roplay/a1/`,
`roplay/sim/calib/tries.py` already loads them) is replayed in the twin from the robot's own look, joints and grip.
The score: how often the twin's verdict (held / slipped / missed) matches what the robot did, per item kind. That
number is what makes an L2 pass mean something. The 12-12 can is the first labelled disagreement (twin: held, robot:
squeezed out); the pick fixes branch reproduces it.

## The scorecard

- One command (`scripts/scorecard.py run --name <label>`) runs L1 and L2 (and the agreement replay) on the current
  code and writes `results/scorecard/<label>.json` plus a one-page diff against the baseline: per item kind, per
  level, the counts and the change, with confidence intervals where the counts are small (`vid2sim/regress` has the
  Wilson intervals and the result cache keyed by code state).
- **Baseline:** g2-runtime 43becaa (12-12, the four branches merged).
- **The merge rule:** a branch merges only if no item kind gets worse beyond noise at any level, or the user accepts a
  stated trade. The report names what got better and what got worse.
- Runs under the Mac sweep lock (max 3 workers); a nightly run on the GPU machines later.

## The robot protocol (L3)

A fixed set: the demo items (can full and empty, Rubik's cube, clear bottle) plus 2-3 others (a cup, a box, a ball),
4 mat spots each, 2 tries per spot, fresh look per try, each try scored and logged. About 1 hour. Repeated after each
batch of merges. Later a standard physical set (YCB) so numbers compare with others'.

## Order of work

1. Build the scorecard from what exists (L1 from the 12-11 capture + 12-05 labels; L2 from the 12-11 looks and the
   spot grid; the agreement replay on the real a1 logs). Baseline 43becaa.
2. Score the pick fixes branch (`worktree-agent-a67f4dbce7c684710`) against it: the first change judged this way.
3. Next robot session: the L3 protocol, first real baseline; the gripper force test (squeeze per mm) feeds the twin.
4. Then iterate on whatever the scorecard says is weakest (today: the eyes' sizes, the can grip, plan time).
