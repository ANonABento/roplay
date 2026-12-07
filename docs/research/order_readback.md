# Order read-back for demo 1 (12-07)

**Twin and dialogue bench only.** Nothing touched the robot. Safety code (safety.py, motion_gate.py, real_g2.py,
speed_cap.py, contact_watch, gate margins), the profile's `control:` 0.3 rad/s cap, configs and CLAUDE.md are
unchanged. No per-item grasp tuning.

Why: on the realistic twin bench (`demo1_realistic_bench.md`, `demo1_reach_anywhere.md`) about 1 item word in 8
reaches the decider misheard (live STT menu words 87.5 %, `docs/voice_models.md`). Every misheard word ended that
order's "three in a row". 10 of 60 items were lost to the decider in every realistic run, and three in a row was
0/20.

## Design

`roplay/orchestrator/readback.py` (a `ReadBack` held by the toolbox as `tb.readback`; the hooks are in `tools.py`,
`brain.py`, `table_job.py` and `voice/table_live.py`).

```
person   "Put the bottle, the cube and the cup in the bin."
decider  order(items="bottle, cube, cap")             one word misheard
robot    "So that's bottle, then cube, then cap, right?"    the harness says it; the turn ends; nothing moves
person   "No, the cup, not the cap."                  -> the decider: order(items="bottle, cube, cup")
robot    "So that's bottle, then cube, then cup, right?"
person   "Yes."                                       -> confirmed; the decider fetches; the queue runs
```

- **No motion without a yes, enforced in code.** While a read-back waits, `fetch`, `pick`, `discard` (and
  `hand_over`) are refused by the toolbox ("the person hasn't said yes yet; nothing moved"), whatever the decider
  calls. The live session's guard (`TableLive._call_guarded`) refuses them too, *before* the eyes look. Only the
  person's yes confirms, and the yes is read from the words (`classify`), not by the LLM. `place` stays allowed:
  it only puts the item in the hand back where it came from, when the person changes their mind mid-lift. That
  undoes the old order and reaches for nothing new.
- **The harness says the read-back** from the order the decider wrote, with no second LLM call. It is one short
  sentence, worded per persona: Rookie "So that's bottle, then cube, then cup, right?", Hothead "Bottle, then
  cube, then cup. Yes?", Burnout "Bottle, then cube, then cup... okay?", Synthetic "Confirm: bottle, then cube,
  then cup.", any other persona "Bottle, then cube, then cup, okay?". A single item: "So that's the cup,
  right?". "Clear the table" reads back as "everything on the table". A persona file may override this with
  `lines.readback`; none does today, and no persona or config file was edited. The list is in fetch order ("then").
- **Answers** (`ReadBack.answer`, run before the decider in `Brain.hear`):
  - **Yes.** Words like "yes", "yeah, go ahead", "that's right" or "yes, the bottle and the cube" (repeating the
    read-back's own items) count. The order is confirmed and the decider carries on, so its fetch runs.
  - **A plain no** ("no", "nope, that's wrong"). The order is dropped and the robot says "Okay, nothing yet. What
    should go in the bin?". There is no decider call.
  - **Anything else** ("No, the cup, not the cap", "yes, but the cup", a new list) goes to the decider. Its
    state block says the order isn't confirmed and to call `order` again with the whole corrected list. A new
    `order` gives a new read-back. The decider's system prompt gets one rule saying this (`READBACK_RULE`).
  - **Nothing usable** ("um", an empty transcript). The robot asks once, "Sorry, was that a yes? The can?", and
    then waits quietly. Nothing moves.
  - **Three corrected read-backs** without a yes. The order is dropped and the robot asks "Sorry, I keep
    mishearing. Could you say it again, slowly?". The next words are a new order, read back again.
  - **Silence, then a late yes.** The voice loop only acts on speech, so silence just waits, with nothing moving.
    A yes more than 30 s after the read-back (`$ROPLAY_READBACK_EXPIRE_S`) gets "Just to check: can, then cube,
    okay?" instead of motion.
  - **Same order again.** If the decider writes the order the person just said yes to (or less of it), it is not
    read back twice. If it adds anything, it is.
- **What the eyes see.** When an order is read back, the ordered words are looked for in the background while the
  line is said and answered (`TableLive.seen_words`). Eyes that can look for several words at once
  (`find_words`: TwinEyes, and RealisticEyes on the bench) do one look for all of them plus the nearest-sounding
  table words. The Thor's eyes take one phrase per look, so there only the early look for the first item is
  used. At the yes, a word that isn't seen *and* has a likely mishearing on the table (the most similar seen word
  not already in the order, `similar` ≥ 0.45) gets "I don't see a cap on the table. Did you mean the cup?". Yes
  to that swaps the word and confirms; no gets "What should I take instead of the cap?". If nothing seen sounds
  like the word, nothing is asked and the fetch's own look decides, as before. Asking in that case too
  (`ask_unseen`) was measured below and is off: those questions were mostly false alarms where the eyes missed a
  real item. A word the person names again after "I don't see it" is not asked about again.
- **On by default in the live session** (`TableLive.open(readback=None)` reads `$ROPLAY_READBACK`, default on).
  Benches and tests that construct the brain directly opt in (`table_brain(readback=True)`, `three_twin.run(...,
  readback=True)`, `realistic_twin --readback`). Everything runs through `Brain.hear`, so twin and robot sessions
  behave the same.
- **Read back single items too.** This was measured (below): skipping costs 11.5 % wrong orders for a single item
  and buys 3.6 s. It is still a switch (`ReadBack.single`).
- **Logs.** Every read-back, answer and verdict goes to the session record (`a4/*_live_*.json`, key `readback`)
  and to the log as `[voice] readback ...` lines. The eyes check is recorded under `out.readback_looks`.
- **Console.** The console has no order area (Plan is read-only, and there is no console-to-brain text channel),
  so there is no confirm button. Confirmation is by voice only. A button would need a new channel into the voice
  process: a follow-up, not done.

## The simulated person (assumptions)

`roplay/orchestrator/readback_sim.Person` is used by both the dialogue bench and the realistic twin bench.

- Every item word the person says reaches the decider misheard at **12.5 %**, as another kind's word. This is the
  realistic bench's model. It applies to the request **and to every correction** (corrections can be misheard
  too), and to the whole request said again after "say it again, slowly".
- The person hears the read-back correctly and **notices a wrong word at 0.9**. This is not measured; a 0.7 row
  is given too. If they don't notice, they say "Yes." and the wrong order runs.
- Half of the corrections name only the wrong word ("No, the cup, not the can."). The other half repeat the whole
  order, so every word is heard afresh and a right word can turn wrong.
- The decider writes a corrected order wrong at **2.3 %** per call (the Gemma bake-off; that was the fast-food
  job). One word is swapped.
- "Yes" and "no" are heard correctly. That is not modelled further: a too-short "yes" being dropped by the voice
  loop is a robot-day check.
- "Did you mean the X?" gets a yes if X is what they meant, else "No, the <word>." (which can be misheard again).
- The eyes in the dialogue bench see a word if an item of that kind is on the table, and miss each item at 1/42
  per look (the measured rate). On the twin bench it is the RealisticEyes look: depth holes, mask noise, and an
  item missed at 1/42. It has its own random generator, so the run's own look draws are unchanged. There is no
  "no usable target" draw for this check, because that 9.3 % is about choosing a grip target, not about seeing a
  word.
- The mishearing model is the bench's random swap to another of 5 kinds. Real STT errors are acoustic neighbours
  ("cap"/"cup"). That makes the "did you mean" suggestion look weaker here than it should be on the robot.

## Dialogue bench: is the confirmed order the one the person meant?

`python -m roplay.orchestrator.readback_sim --n 2000`: the real Brain, toolbox and ReadBack with a scripted
decider, 2000 orders per row, no motion. "Order right" means the confirmed order is exactly the intended one.
"Wrong-item orders" means at least one word the person didn't ask for got confirmed. Talk time is defined under
"Time cost" below. With n = 2000 the standard error is about 0.4-0.5 points near 96 %.

| items | read-back | eyes check | notice | order right | wrong-item orders | rounds (mean / max) | talk s (median / mean / p90) |
|---|---|---|---|---|---|---|---|
| 3 | off | - | - | **66.6 %** | 18.0 % | - | 0 |
| 3 | on | off | 0.9 | 96.1 % | 2.3 % | 1.40 / 7 | 5.6 / 8.7 / 14.3 |
| 3 | **on (default)** | **on, ask only with a likely mishearing** | 0.9 | **95.6 %** | 2.7 % | 1.39 / 7 | **5.6 / 8.6 / 14.3** |
| 3 | on | on, also ask with no suggestion | 0.9 | 96.8 % | 1.8 % | 1.52 / 7 | 5.6 / 10.1 / 19.9 |
| 3 | on | off | 0.7 | 87.1 % | 7.6 % | 1.26 / 6 | 5.2 / 7.4 / 13.5 |
| 3 | on | on | 0.7 | 87.5 % | 7.7 % | 1.31 / 5 | 5.2 / 7.9 / 13.9 |
| 1 | off | - | - | **88.5 %** | 11.5 % | - | 0 |
| 1 | on | off | 0.9 | 98.9 % | 1.1 % | 1.12 / 4 | 3.6 / 4.4 / 8.3 |
| 1 | **on (default)** | on | 0.9 | **98.8 %** | 1.3 % | 1.14 / 4 | **3.6 / 4.5 / 8.7** |
| 1 | on | on, also ask with no suggestion | 0.9 | 99.4 % | 0.7 % | 1.17 / 4 | 3.6 / 4.9 / 9.1 |
| 1 | on | off / on | 0.7 | 95.9 / 95.5 % | 4.2 / 4.5 % | 1.09 / 1.10 | 3.6 / 4.3 / 4.0 |

Reading it:

- **The read-back turns 2 in 3 right orders into 24 in 25** (66.6 → 95.6 %). What is left is almost all the
  person not noticing a wrong word (it scales with 1 − notice: 87 % at 0.7) plus the rare correction that is
  misheard again into another wrong word that then goes unnoticed.
- **The eyes check adds nothing measurable here** (95.6 vs 96.1 %, within noise) in the default mode. Asking
  about every unseen word gains about 1 point at 3 items, but costs 1.5 s more on the mean and 5.6 s more at p90,
  because about 7 % of orders get a false "I don't see it" (the eyes miss one of 3 items at 1/42 per look). The
  bench's random-swap mishearing rarely gives a similar-sounding seen word, so the suggestion question rarely
  fires. On real acoustic mishearings ("cap"/"cup") it should fire when it matters. That is unmeasured; keep it
  as the cheap mode.
- **Single items: read them back** (88.5 → 98.8 %, +3.6 s median). Without it, 11.5 % of one-item orders go for
  a word the person didn't say: a wrong item in the bin when that kind is on the table, else a look, a refusal
  and a question. That costs more than 3.6 s on average (a pick-and-drop is ~50 s) and isn't "properly". Measured,
  so not skipped.

## Realistic twin bench: before / after

`python -m roplay.orchestrator.realistic_twin --table both --seeds 0..9 [--readback]`, on this branch (g2-runtime
a2c621f + this change), with the same 20 scenes. "Before" is without `--readback` and runs the code path exactly
as at a2c621f, because `table_brain` defaults to no read-back. "After" uses the default read-back with the eyes
check (RealisticEyes `find_words`). Both ran at the same time on this Mac, as two processes.

| bench (20 realistic scenes) | 3 in a row | asked items in the bin | orders confirmed right | wrong items in the bin | false "in the bin" | items lost to the decider |
|---|---|---|---|---|---|---|
| before (no read-back) | **0/20** | **24/60** | 14/20 | 1 | 0 | 10 |
| **after (read-back)** | **1/20** | **20/60** | **20/20** | **0** | 0 | **0** |

Why the asked items didn't go in (the last failed fetch of each):

| reason | before | after |
|---|---|---|
| decider (word misheard and not caught) | 10 | **0** |
| reach / planning | 13 | 19 |
| grip (slipped in every rehearsal) | 8 | 10 |
| perception (the look had no usable target) | 2 | 7 |
| other (pick: fingers stalled on an edge) | 3 | 4 |

Errors injected over the 20 runs:

- request mishearings: the same **11** in both runs, because the request draws are identical;
- correction mishearings: 2 (after only);
- "no usable target" looks: 8 before, 12 after;
- items missed by a look: 22 before, 23 after (+1 in the read-back's own look).

Read-back rounds: 14 orders took one round, 4 took two, 2 took three. All 11 misheard words were caught, and so
were both misheard corrections.

**The read-back did what it is for. The bench's three in a row barely moves, because the arm is now the limit.**

- **It removed the decider's losses completely** (10 → 0 items; 20/20 orders right, 0 wrong items in the bin).
- **Asked items in the bin went *down*, 24 → 20, and that is not the read-back's doing.**
  - The 10 recovered items were all attempted, and none went in. They are cubes, cans and paper cups in hard
    spots, and they failed on reach and grip like the rest. Before, they had never been tried.
  - Four other items that went in before did not go in after. A changed order changes which looks happen and in
    what order, so the shared random draws shift: "no usable target" was drawn 12 times after vs 8 before, at the
    same 101 looks. The physics run to run is also not bit-reproducible (`demo1_reach_anywhere.md`: the same scene
    gave 2 vs 0 items).
  - With 20 scenes, a 24 vs 20 difference is inside that noise. The earlier reports measured 15-18/60 with errors
    and 23-30/60 without.
- **What bounds three in a row now.** It is the scene-only ceiling, i.e. the bench with no perception or decider
  errors: 1-3/20 three in a row and 23-31/60 items (`demo1_reach_anywhere.md`). That is reach and grip on the hard
  kinds (5.5 cm cube, 8 cm paper cup, can). The read-back takes away the decider's share of the gap between the
  realistic bench and that ceiling. The rest is reach, grip and perception (Track D / the grip prior, not this
  change).
- **Expected product.** P(three in a row) ≈ P(order right) × P(the arm does all three). The dialogue bench gives
  P(order right) of 0.67 without the read-back and 0.96 with it. So on any table where the arm can do three in a
  row, the read-back lifts the voice part's success by ×1.43. On the optimistic bench's tables (8/10 when the order
  is right), that is about 5.4/10 → 7.6/10 with measured mishearing.

Time on the bench, wall time per order:

- median 85 s before and 94 s after;
- the read-back's eyes check is a twin look of 0.6-1.8 s wall here, and the bench waits for it before the person
  answers;
- the rest is the extra items attempted;
- per fetched item, look + rehearse + motion + check had a median of 41.7 s before and 35.9 s after, so the
  read-back adds nothing per item.

## Time cost per order

`talk_seconds` estimates the time the read-back adds from the voice's measured latencies (`docs/voice_models.md`,
11-30 live turns). The twin bench has no audio, so this is an estimate, not a measurement. Per exchange it
counts:

- TTS first audio 0.25 s (Qwen3-TTS 1.7B; the read-back is never a cached line);
- the line at 2.5 words/s;
- the person's 0.4 s gap and their answer at 2.5 words/s;
- end of turn 0.52 s (board silence 224 ms + STT ~165 ms + check/link ~130 ms);
- plus 0.4 s of decider when the answer was a correction.

The decider call after the yes is not extra: without a read-back the decider makes that same fetch call after
the order receipt.

| | median | mean | p90 |
|---|---|---|---|
| 3 items, one round ("..., right?" "Yes.") | 5.6 s | | |
| 3 items, all orders (dialogue bench) | 5.6 s | 8.6 s | 14.3 s |
| 1 item, all orders | 3.6 s | 4.5 s | 8.7 s |
| realistic bench, 20 orders | 5.6 s | 8.6 s | 21.5 s (2 orders took 3 rounds) |

**On the robot most of a clean round should be hidden behind the first look.** The early look for the first
item (`prelook`) starts as the request ends, from the decider's prefetched `order(...)`. It takes about 5-6 s on
a warm eyes worker (`dress_rehearsal_1208.md`: 5.6-7.5 s). The fetch claims it if it began at most 6 s earlier
(`PRELOOK_MAX_AGE_S`). One clean round (~5 s with the yes's end of turn and the decider) finishes about when that
look does, so the first pick should start only ~0-1 s later than without the read-back. A correction round
(≈ +6-8 s) is real added time, and it pushes the early look past 6 s, so the fetch looks again (+~5 s). This
overlap is reasoned from the timings, not measured: it is check 3 below.

## Example dialogues

These are from the dialogue bench (`readback_sim`, seed 5, various personas), word for word as the harness said
them. "Sure." / "Got it." / "Okay." are the scripted decider's own lines.

1. Clean, Hothead, wants can, bottle, cube (3.97 s):
   - P: "Put the can, the bottle and the cube in the bin, please."
   - R: "Sure." "Can, then bottle, then cube. Yes?"
   - P: "Yes."
   - The fetch starts.
2. One word misheard, Rookie, wants bottle, can, paper cup ("paper cup" heard as "can"; 13.1 s):
   - R: "So that's bottle, then can, then can, right?"
   - P: "No: the bottle, the can, the paper cup."
   - R: "Got it." "So that's bottle, then can, then paper cup, right?"
   - P: "Yes."
3. The decider garbles the correction, Burnout, wants paper cup, sock roll, bottle (20.7 s):
   - R: "Sock roll, then sock roll, then bottle... okay?"
   - P: "No, the paper cup, not the sock roll."
   - R: "Paper cup, then can, then bottle... okay?" (the decider wrote "can" for "sock roll": the 2.3 %)
   - P: "No: the paper cup, the sock roll, the bottle."
   - R: "Paper cup, then sock roll, then bottle... okay?"
   - P: "Yes."
4. Single item, Hothead, wants the can (8.7 s):
   - R: "The paper cup. Yes?"
   - P: "No, the can, not the paper cup."
   - R: "The can. Yes?"
   - P: "Yes."
5. Not noticed (the residual), Rookie, wants bottle, cube, sock roll:
   - R: "So that's paper cup, then cube, then sock roll, right?"
   - P: "Yes."
   - The paper cup is fetched instead of the bottle (if a paper cup is on the table).
6. Corrections misheard again, so start over, Rookie (47.6 s, the long tail):
   - Three read-backs, each with a different wrong word.
   - R: "Sorry, I keep mishearing. Could you say it again, slowly?"
   - P: the whole request again.
   - Two more rounds, then "Yes." The confirmed order was right.
7. The eyes check (from `tests/test_readback.py`; on the robot this needs a similar-sounding seen word):
   - P: "The bottle and the cup."
   - R: "So that's bottle, then cap, right?"
   - P: "Yes."
   - R: "I don't see a cap on the table. Did you mean the cup?"
   - P: "Yes."
   - The order becomes bottle, cup, confirmed, and the fetch starts.
8. Plain no:
   - R: "So that's the can, right?"
   - P: "No."
   - R: "Okay, nothing yet. What should go in the bin?"
9. Silence:
   - R: "So that's can, then cube, right?"
   - (45 s, nothing said)
   - P: "Yes."
   - R: "Just to check: can, then cube, okay?"
   - P: "Yes."
   - The fetch starts.

## Tests

`tests/test_readback.py` (32 tests; one of them on the twin with the twin eyes):

- answer classification (18 cases);
- every persona reads back in one short question;
- nothing moves before the yes: the decider's fetch and a direct `pick` are refused, the skills are never called,
  and the fetch runs after "Yes.";
- the correction path (re-parse, new read-back, round count);
- a plain no;
- silence then a late yes, which reads back again;
- unclear answers, asked once then waited for;
- the eyes question and the swap on yes;
- no question without a likely mishearing;
- a word insisted on after "I don't see it";
- the start-over after 3 rounds;
- the same order re-written after a yes, not read back twice;
- cancel clears the wait;
- the live session's guard refusing a fetch before any look, and `seen_words` on the twin eyes.

Existing tests: test_table_live, test_three_in_a_row, test_live_eyes, test_table_live_safety, test_pick_recovery,
test_table_job, test_brain, test_brain_link, test_realistic_twin, test_models, test_system_state and test_bakeoff*
all pass. Where the read-back legitimately changes things:

- **`test_three_in_a_row::test_one_fetch_runs_the_order_with_a_fresh_look_each_and_checks_each_drop`** now runs
  with the read-back (the live default). It checks that the read-back line is said, that nothing is looked at or
  moved before "Yes.", and then the same three-item queue as before. Its scripted decider changed from "by
  assistant-message count" to "in sequence", because the read-back adds a robot line.
- **Opened with `readback=False`.** These tests are about eyes, pauses, stops, safety and recovery, not the order
  dialogue. Their scripts order and fetch in one turn, which is the pre-read-back flow. Their expected results are
  unchanged.
  - `test_live_eyes` (its `real` fixture and two direct opens);
  - `test_pick_recovery`'s live run;
  - `test_table_live_safety._table`;
  - `test_table_live._table`;
  - `test_three_in_a_row::test_the_queue_stops_when_the_person_speaks`.
- The bake-off, fast-food and `table_session` paths don't use the read-back (`ToolBox.readback` is None), so their
  golds are untouched.

## Robot-day checks

1. **A short "yes" reaches the brain.** The voice loop skips utterances under 0.3 s (`run_streaming
   min_seconds`), and treats "yeah" / "okay" / "yes" said *over* the robot as a backchannel. Those are kept only
   if they land as the reply ends (`keep_skipped`). Check:
   - a crisp "Yes." after the read-back;
   - "yeah" overlapping its last word;
   - "yes" said mid-read-back. That one is expected to be dropped, and the robot then waits; say it again.
2. The read-back line plays as one sentence on the persona's voice, and the list is intelligible ("then"
   between items). Try a 3-item order on Rookie and Hothead.
3. **The early look overlaps the read-back.** In the log, the first fetch's look should say `using the early look`
   after a one-round read-back. If it says `not used: it began X s ago (over 6 s)`, the read-back costs a full look
   (~5 s). Then consider claiming the early look on the yes, or a longer `PRELOOK_MAX_AGE_S` for the read-back
   case (its freshness checks still apply).
4. `[voice] readback ...` lines, and the session record's `readback` list, show read back / heard / verdict /
   confirmed for each order.
5. A correction ("No, the cup, not the can") gives a new read-back with the cup. Gemma must call `order` with the
   whole corrected list; the bench's decider is scripted, so this is Gemma's first test on it. Also check that a
   plain "No." drops the order with no motion, and that "um" is asked once.
6. Nothing moves before the yes: try to make it fetch ("just do it", silence, "hmm"). The receipts must say
   "hasn't said yes yet".
7. The eyes check on the Thor only knows the first item's early look (one phrase per look). With a first word that
   isn't on the table and nothing similar seen, nothing is asked, and the fetch's look says "I can't see ...", as
   before.

## Limits and follow-ups

- The decider is scripted in both benches. How Gemma turns "No, the cup, not the can" into the full corrected
  list is untested (robot-day check 5; a bake-off case would be the next step).
- 0.9 notice is an assumption. At 0.7 the read-back still takes 3-item orders from 67 % to 87 % right.
- Mishearing as a random swap among 5 kinds underrates the eyes' suggestion. Real STT confusion pairs would make
  the dialogue bench more honest: record them on robot day from the `[voice] readback heard` lines.
- The eyes check on the Thor needs a multi-phrase look in the eyes worker to cover every ordered word: one capture
  and encode, then SAM 3 text per phrase, ~0.3 s each on the Mac. That is a follow-up in `eyes_scene.py --serve`.
- No console confirm button (no order area, no console-to-brain channel).
- Talk time is estimated from measured latencies, not measured with audio.
