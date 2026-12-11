# Safety and rehearsal rules: review for decisions (12-10)

Every rule in the code that can refuse, stop, slow or veto a motion or a pick was listed, with its number,
where it lives, and whether it was measured or assumed. That inventory is in the appendix. This page groups
the rules and proposes a change for each group. Nothing has been changed yet: each **D-number** below is a
decision for the user.

**Principles (user, 12-10):**
- **Agnostic:** a person is an obstacle like any other. No person-specific slow mode.
- **Real failures are data:** a slip or a too-heavy item on the real robot is acceptable and is logged. The
  twin shouldn't veto a pick on made-up worst cases.
- **Still protect the hardware and people.**

## Keep as they are (hardware protection, operator control)

- **Hardware:** vendor joint limits plus a 0.035 rad margin, the elbow never straightening (-0.1 rad), the wrist
  rule (|j6|+|j7| <= 1.92), the HAL watchdog (15 ms), the health and e-stop fields, stale joints, HAL refusals,
  `OutOfRange`, the 2.0 rad/s hard ceiling, the first-tick glide (12-05 incident), the one-mover lock,
  `enable_low_latency` off, the item-too-wide refusal (the gripper's real opening), and the base held for demo 1.
  (C1-C5, C7-C9, A5-A6, A12-A15, B1, B9-B10, B16, D3-D4, D26, G9)
- **Operator control:** gate, dead-man, START only at the start pose, hold-to-release buttons, voice barge-in
  stop, the stop-test-only path above 0.3, DRIVE limits. (A1-A4, A7-A9, A16, A18, A19)
- **Data rules:** grip-family memory, re-finding a missed item near its old spot, put-back only to where it came
  from. (D23-D25)

## Decisions

### D1. Replace "a person may be near" with a live obstacle watch (speed from separation, any obstacle)
**Now:** every run assumes a person is in reach: 0.3 rad/s per joint, 0.25 m/s at every link point,
0.5 rad/s² (B2-B4). Faster classes (reaching at 1.5 rad/s) only with the operator-only flag (B7) or a person
watch that demo 1 doesn't have (B8). The 0.3 cap has no documented origin. Stop tests passed up to 2.0 rad/s.
**Gap that makes this matter:** obstacles are checked against one look before each pick. Nothing watches while
the arm moves, so anything that enters afterwards is invisible.
**Proposal:**
- Build a watch of the workspace from the LiDAR and head depth that flags anything new or moving, whatever it
  is. The arm's speed comes from the distance to the nearest such thing (ISO/TS 15066 speed-and-separation,
  applied to any object). Full class speed when clear, slower as it nears, stop inside the protective distance.
- Until the watch exists: class speeds only in supervised sessions with the operator at the e-stop (today's
  operator-only flag). Proposal: make that the default for demo sessions, said loudly at START.
**Decide:** the interim default (operator-only on in supervised sessions?), and building the watch next.
**Done 12-10 (user: yes):** real-arm sessions from the console run `--speed operator` (ROPLAY_OPERATOR_ONLY=1:
reaching up to 1.5 rad/s, arm points under 1.0 m/s), said loudly at Start session; Setup `speed = near` brings the
NEAR caps back. The live obstacle watch is step 2.

### D2. The twin stops vetoing picks on worst-case physics
**Now:** items rehearse at weight +1σ and friction −1σ (D16). For an unknown item that is about 2.2× the guessed
weight and friction 0.35. A slip in the twin then vetoes the real try (D17). This is the largest cause of
rehearsal failures (12-09: 17 of 42).
**Proposal:**
- Rehearse at the best guess, not the worst case.
- A twin slip ranks the grip lower instead of vetoing; the best grip is tried for real.
- Turn the lift probe on (G6, off today): lift 2 cm, check the finger width, then carry. A real slip happens
  just above the table, is logged per grip and kind (the grip log already feeds the grip choice), and the
  robot says so and tries again.
**Decide:** yes / no.
**Done 12-10 (user: go):** best guess by default (`ROPLAY_FAIL_SAFE_PHYSICS=1`: the worst case); a twin slip is
rehearsed again held firm (`rehearse.held_firm`: friction 1.5, mass x0.5) so the whole path is still checked, and
the pick goes ahead with `slip_risk` (`ROPLAY_SLIP_VETO=1`: the veto). The lift probe stays OFF: its 0.5 mm fall
threshold is under the reading's noise (audit MOT-06/07); one robot measurement (the reading's sd in a still
hold) first. Until then a real slip drops the item during the lift or the carry.

### D3. Head moves: scale the command to the measured speed, and require the dead-man
**Now:** the head is commanded at 0.3 rad/s but peaks at 0.75 (measured 12-10; 0.15 → 0.39). It is a one-shot
command that STOP can't halt, and it needs no dead-man (F1-F3).
**Proposal:**
- Command = cap / measured ratio (~0.12 for a 0.3 peak), the ratio kept in the profile as a measured value.
- Head moves need the dead-man like the arms.
- Re-measure on the robot.
**Decide:** yes / no, and whether the head's cap should be 0.3 or follow the arms' classes (D1).
**Done 12-10 (user: go):** head commands go out at the cap / 2.6 (profile `head_motion.command_peak_ratio`,
mirrored in `g2math.HEAD_PEAK_RATIO`, a test pins them) and need the dead-man (`capture_view._head_to`, the nod).
Time budgets use the head's real mean (~0.14 rad/s). To do: re-measure on the robot (the same 0.3 rad turn).

### D4. Side sweep on by default (after D3)
**Now:** off until a robot check (E11). Checked 12-10: it works and reaches what the forward look couldn't.
**Proposal:** on by default once D3 is in. The unseen-space rule (D8) stays: unseen space is where an unseen
person or thing could be, so it is the general obstacle rule. The sweep shrinks it instead of loosening it.
Then the targeted look for anything still blocked.
**Decide:** yes / no.
**Done 12-10:** on by default in live looks (`ROPLAY_EYES_SWEEP=0`: off), after the head re-measure.

### D5. Hand-speed caps along the grasp lines, from measured tracking
**Now:** straight hand lines at 0.10 m/s, grasp lines 0.08, carry 0.12 (B12), "slow until the real arm's
tracking is measured". Tracking is now measured (7-16 mrad at 1.0-1.5 rad/s). These lines are most of the motion
time (12-08 twin: 563 of 771 s).
**Proposal:** raise them in the twin (e.g. 0.25 / 0.15 / 0.4 m/s), check the tube and the grip outcomes, then
the robot.
**Decide:** yes / no (twin first).
**Bench 12-10** (`results/dynamic_speed_1210b`, the kept demo scenes, 10 x 3 items; after fixing the bench's gate
folder): NEAR 8/10 three in a row, 28/30, 27.1 s/item (= the 12-08 reference); operator speed 7/10, 27/30,
14.3 s/item, tube max 30 mrad, no safety stops; operator + hand scale 2.5: identical (14.1 s). **The hand-line
caps don't bind**: at operator speed the approach class (0.4 rad/s, 1.0 rad/s²) is 427 of 636 class-seconds.
`hand_speed_scale` stays 1.0 (no gain). The one extra miss at operator speed (demo_table 0 and 4: the cube) is
the gap widening with speed (20 -> 26 mm at 1.5 rad/s, D7 of the inventory): the reach to a near-edge cube
fails by 55 mm. Next speed knobs: the approach class, and the gap from measured error (D6).

### D6. Clearance gaps from measured error, not guesses
**Now:** 20 mm rehearsal gap, 23 mm planner gap, 30 mm trunk gap and a 10 mm lean-sag allowance (D2, D10-D12),
sized for perception error at 0.3 rad/s. The gap already grows with speed from measured tracking (D7).
**Proposal:** keep them until the capture session measures the eyes' centre error, then set the gap from it
plus tracking.
**Decide:** OK to wait for the data?

### D7. A tube trip shouldn't put the robot out of service on its own
**Now:** any `SafetyViolation` (including leaving the 0.10 rad tube) puts the voice session out of service
until staff reset it (`table_live.py`, `NO_RECOVER`).
**Proposal:**
- A tube trip stops the arm, then a fresh look, a rehearsed way back and a retry. Out of service only after two
  trips in a row.
- Operator STOP, `HalRefused` and `OutOfRange` stay as they are: a person looks first.
**Decide:** yes / no.
**Done 12-10 (user: go):** `table_live.TUBE_TRIP`: the first trip in a row runs the rehearsed way home
(`_recover_home`, the software-error path's, refused with an item in the hand or the robot unhealthy) and the
session stays in service; a second in a row, an operator STOP, a HAL refusal: held as before.

### D8. The read-back before acting
**Now:** the order is read back and must get a yes before any look or reach (E10), which costs ~2-3 s.
**Proposal:** read back while starting. The robot says "the red can, into the bin" as it begins. A "no" or a
correction holds the arm through the barge-in hook (A16), which already exists. Ask first only when the words
were unclear or there are several candidates.
**Decide:** yes / no.
**Moved to step 2 (pre-planning), 12-10:** looks already start before the yes (the brain's early look);
what's left is the arm starting before it, which belongs with pre-planned picks, and the read-back is the brain's
own design work (`brain_skills_design.md`).

### D9. Bugs and inconsistencies to just fix
- **Grab abort on "fingers too wide":** already fixed 12-08 (the +4.7 mm reading offset is applied and the
  item's width spread is passed; `grab.py` ~1197). The survey read the 12-08 audit, not the code: nothing to do.
- **RESET's drive home** had no clearance check (B14). **Done 12-10:** the console checks the straight line in the
  twin first (`roplay/runtime/g2/home_line.py`: the robot itself and the newest look's table and items) and refuses
  a blocked one with the reason.
- **Two look-age limits** (300 s fresh-look rule, 120 s scene check: E1, E3). **Done 12-10:** one number, the profile's
  `scene_checks.max_look_age_s` (120 s; the stricter one already won). With the always-ready
  scene (a look kept fresh in the background), the limit matters less.
- **Gripper force:** no force limit in our code (F4). Note only for now: fragile items later.

### D10. Wait for their tests
- **Torso held** until the one-pick torso test (runbook step 6) (C6).
- **Stance placeholders:** 0.5 kg assumed payload, 6 cm centre-of-mass margin (C10), until lean tests.
- **Scene-check bounds** (E3): guesses, but they only catch broken looks; refit after the capture session.

## Appendix: the inventory

Rule ids (A1-G14) as above; the full table with file:line, numbers and sources is `safety_inventory_1210.md`:
A gate and dead-man (A1-A19), B speed and acceleration caps (B1-B16), C joint and limit rules (C1-C11),
D rehearsal and planning vetoes (D1-D28), E perception gates (E1-E11), F one-shot vendor commands (F1-F6),
G anything else (G1-G14). Key facts this page relies on were checked in the code on 12-10:
`roplay/sim/gate.py:31` (REHEARSE_GAP 0.020), `roplay/motion/cartesian.py:17` (TCP_SPEED 0.10),
`roplay/runtime/g2/freshlook.py:33` (300 s) vs the profile's `scene_checks.max_look_age_s` (120 s),
`roplay/voice/table_live.py:101-103` (NO_RECOVER), `roplay/sim/tabletop.py` `conservative_meas` (0.25 kg, μ 0.35
for the 12-10 cube).
