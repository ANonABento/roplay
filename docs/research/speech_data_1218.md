# Speech data 12-18: our own STT training set, recorded through the G2

Goal (roadmap "Later" -> "Our own speech model"): fine-tune the streaming STT (Nemotron streaming 0.6B; Parakeet the
fallback, Whisper the re-check) on audio as the G2 actually hears it: its fans, room echo, its own voice over the
person, crowded rooms, many accents. This job made the data, a held-out test set played through the robot, and the
baseline the fine-tune has to beat. The fine-tune is a separate job (plan at the end).

Code: `scripts/speech/` (branch `speech-data`). Data: `~/roplay-cb/speech/` on the Spark (everything),
`~/roplay_data/speech/` on the Mac (playback set + robot recordings). Nothing is committed but code and this doc.

## 1. Models and licences

| what | model | licence | use |
|---|---|---|---|
| speech generation | Qwen3-TTS 12Hz 1.7B **VoiceDesign** (`Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign`, pip `qwen-tts`) | Apache-2.0 (weights and code): training a commercial model on its output is allowed | every synthetic voice (targets, crowd, the robot's persona lines) |
| room simulation | pyroomacoustics (image-source shoebox) | MIT | room impulse responses |
| baseline STT | Nemotron speech streaming EN 0.6B (NeMo) | NVIDIA Open Model License (as used live) | the baseline numbers |

Downloaded on the Spark: the Qwen3-TTS weights (VoiceDesign 1.7B, Base 1.7B, the 12 Hz tokenizer), the Nemotron
checkpoint, pip packages. **No speech or noise dataset was downloaded.**
Not used: F5-TTS (CC-BY-NC weights), and no cloning of any real person: every voice is a text description (voice
design). Chatterbox (MIT), CosyVoice 2/3 (Apache-2.0) and Higgs Audio v2 (Boson community licence: check the
user-count clause before use) are the next candidates if more acoustic variety is wanted (section 7).

## 2. Speakers

`scripts/speech/speakers.py`: each speaker is accent x age band x gender x timbre, written as one VoiceDesign
instruction ("A sixty-five-year-old woman with a slightly raspy voice, speaking English with a Scottish accent from
Glasgow."). Per utterance a speaking style is appended: calm, fast, slow, hesitant, quiet, raised, impatient,
cheerful, tired.

- **180 training speakers, 36 held-out test speakers, 24 crowd speakers** (babble only, never a target), plus the
  robot's own persona voices (configs/personas designs: synthetic/Glagios, Mateo, Rookie, Burnout, Hothead).
- 46 accents: US (general, Southern, New York, Boston, Midwest, Californian, AAVE), British (RP, London, Manchester),
  Irish, Scottish, Welsh, Australian, New Zealand, Canadian, South African, Indian (incl. South Indian), Pakistani,
  Korean, Mandarin, Cantonese, Japanese, Vietnamese, Spanish, Mexican, Colombian, Brazilian, French, German, Italian,
  Russian, Polish, Nigerian, Kenyan, Ghanaian, Filipino, Lebanese Arabic, Gulf Arabic, Persian, Turkish, Israeli,
  Indonesian, Thai, Jamaican. Every accent at least 3 times in training.
- Ages: child 18, teen 25, young adult 50, adult 41, older 35, elderly 11 (training); female 106 / male 74.
- The full list (id, design, accent, age, gender, timbre) is `~/roplay-cb/speech/meta/speakers.json`; it is
  reproducible from the script and its seed.
- Caveat: VoiceDesign accents in English are approximate (strong for Indian, Spanish/Mexican, French, Korean-type
  prosody; weaker for subtle regional US/UK ones). Speaker identity is the description: the same description gives a
  close but not identical voice each utterance, which adds variety but makes "speaker" a soft label.

## 3. Texts

`scripts/speech/texts.py`: templates + slot lists + hand-written (LLM-authored) sentence pools. Categories:
pick commands (items from the scorecard kinds, demo props, `configs/vocab`), yes/no read-backs, persona names
(Glagios, Mateo, Rookie, ...), stop words, greetings, questions about what it sees, chit-chat, navigation, the
demo-2 food menu, open speech. 15 % hesitant variants with fillers written into the text ("grab the, uh, the
silver one"), corrections in pick/food/read-back ("put the cup, no wait, the yellow ball in the bin"). Exact
transcripts; `items` lists every item name said (for item-name accuracy).

Held-out texts: the hand-written pools are split by hash (20 % test), the 30 lines of the 12-12 STT set
(`stt_set_1212.md`) are test only, and no test text appears in training, except the closed sets of short command
words (stop, yes/no, greetings), which must be trained; for those the held-out property is the speaker.

## 4. Counts

| set | utterances | hours | speakers | where (Spark, `~/roplay-cb/speech/`) |
|---|---|---|---|---|
| clean training speech | 19,922 | 13.3 h | 180 (46 accents) | `clean/train/*.flac` (24 kHz), `meta/clean_train.jsonl` |
| software scenes of it (2 per utterance) | 39,844 | 37.1 h | 180 | `aug/train/*.flac` (16 kHz), `meta/aug_train.jsonl` |
| held-out test speech (clean) | 400 | 0.24 h | 36 (36 accents) | `clean/test/`, `meta/clean_test.jsonl` |
| held-out software scenes (2 per utterance) | 800 | 0.7 h | 36 | `aug/test/` |
| crowd voices (babble source) | 336 | 0.19 h | 24 | `clean/crowd/` |
| robot persona lines (echo source) | 120 | 0.1 h | 6 personas | `clean/robot/` |
| playback set (Mac -> robot) | 9 blocks | 58 min of audio | | `playback/` (+ Mac `~/roplay_data/speech/playback/`) |
| robot recordings, raw 6 ch | 10 blocks + 5 pilot | 1.0 h | | `robot/rec/` (+ Mac `~/roplay_data/speech/robot/rec/`, Thor `~/speech_rec_1218/rec/`) |
| robot, aligned utterances | 1,080 (400 held-out, 680 training) | 0.7 h | | `robot/aligned/<block>/<id>.raw.flac` + `.beam.flac`, `robot/manifest.jsonl` |
| robot, noise-only / echo-only | 6 fan + room-tone stretches, 3 robot-only stretches | 4.2 min | | `robot/noise/`, `robot/echo/` (6 ch) |

Training texts by category: pick 5,447, open 2,816, chit-chat 2,219, yes/no 2,139, stop 2,130, greetings 1,873,
food 1,477, what-it-sees 735, navigation 569, persona names 517. Styles: hesitant 5,717 (fillers in the text, or the
style alone), calm 4,093, fast 2,368, raised 2,361, impatient 1,382, slow 1,040, quiet 1,022, tired 991,
cheerful 948. 56 generations (0.3 %) were dropped as runaways (longer than the text can take).

Software scene mix (per copy): clean room 14 %, babble 21 %, cafe 14 %, fan-like noise 14 %, robot echo 14 %,
mix (babble or cafe + fan + 35 % robot echo) 21 %; RT60 0.15-1.5 s, talker 0.4-4 m, level -38..-18 dBFS. The fan
noise is a shaped placeholder (3-7 kHz hump + rumble + tones, from the pilot's spectrum) until the real fan
recordings (`robot/noise/`) are mixed in by the fine-tune's loader.

NeMo manifests for the fine-tune (`manifest.py`, `manifests/`): `train.json` 58,762 rows / 49.3 h (clean 12.8 h,
software scenes 35.7 h, robot-played training utterances 0.4 h beam + 0.4 h mic 0), `val.json` 2,364 rows / 1.9 h
(5 % of the training speakers held back), `test_robot.json` + `test_robot_raw0.json` (the gate, 400 rows each),
`test_clean.json`, `test_aug.json`, `noise.json` (robot noise / echo stretches). The script asserts no test speaker
and no test text (outside the closed command words) is in train or val.

## 5. Robot recordings (12-18, 01:10-02:14 PST, 64 min of robot audio time)

**Setup.** The G2 stood near the Mac; the Mac played through a Beats Pill (Bluetooth, the default output; every block
refuses to start on any other device). The robot's raw 6-channel capture (4 mics + 2 speaker references, 16 kHz,
from the HAL topic `/aima/hal/audio/capture`) was recorded by `scripts/speech/thor_rec.py` from
`~/speech_rec_1218/` on the Thor (the repo's `HalMic`/`HalSpeaker` imported read-only from `~/roplay_git`; no
motion API; speaker volume left as it was). `scripts/speech/run_robot.py` drove each block: busy check on the Thor
(no roplay voice / nav / rally / console process; the console was not running), recorder start, Mac volume,
`afplay`, wait. Nothing moved.

**Pilot (level ladder, Mac volume -> speech over the fan floor, 100-3000 Hz band, median per utterance):**

| Mac volume | 100 | 80 | 60 | 45 | 30 |
|---|---|---|---|---|---|
| speech over floor | +16.9 dB | +13.6 dB | +7.0 dB | +1.8 dB | +0.7 dB |
| mic peak | -8.8 dBFS | -10.4 | -16.3 | -20.2 | -20.6 |

Fan floor: the mics sit at -29 to -34 dBFS RMS (fans), reference channels at -89/-90 dBFS when the robot is silent.
Chosen ladder for scenario 1: volumes 100 / 60 / 45 (+17 / +7 / +2 dB). Everything else at 100.

**Blocks recorded:**

| block | what | Mac volume | utterances | min | speech over fan floor (median) |
|---|---|---|---|---|---|
| s4_silence | fans + room tone only (chirps) | 100 | 0 | 3.1 | |
| s1_l1 / s1_l2 / s1_l3 | set A, fans only, three levels | 100 / 60 / 45 | 120 each | 4.9 each | +18.0 / +7.0 / +2.1 dB |
| s2_babble | set A + 3-8 crowd voices mixed at the Mac, SNR 3-15 dB | 100 | 120 | 4.9 | +12.5 dB |
| s3_overlap | set B while the robot talks from its own speaker (51 persona lines, 0.4-2.5 s apart; reference channels at -26 dBFS) | 100 | 100 | 4.0 | +20.3 dB (incl. robot) |
| s4_robot | robot talking alone (echo-only) | 100 (chirps) | 0 | 1.6 | |
| s5_test | **held-out set**, clean | 100 | 200 | 11.0 | +17.8 dB |
| s5_test_noisy | **held-out set** + babble, SNR 3-12 dB | 100 | 200 | 11.0 | +10.9 dB |
| s6_mixed | 100 more training utterances of the long categories (pick, food, nav, chit-chat, open) | 100 | 100 | 6.5 | +18.2 dB |

Caveat on s1-s3: sets A and B were drawn while generation, which runs shortest texts first, had only finished the
short ones, so they are stop words, yes/no answers and greetings (useful: those are the words that must not be
missed). s6_mixed was added for the long categories. The held-out blocks (s5) are the full category spread
(61 pick, 30 lines of the 12-12 set, 18 food, 15 persona, 14 nav, 13 see, 11 greet, 11 stop, 10 yes/no, 9 open,
8 chit-chat; 84 item names).

The HAL delivered every sample: per block the sample count matches the wall time at 16000 Hz (no drops; the longest
gap between HAL frames was 125-253 ms, buffered, not lost). The Mac's volume was put back (80) after the run.

**Alignment.** Every block has a 0.4 s log chirp (400-6000 Hz) at the start, about every 30 s between utterances,
and at the end. `scripts/speech/align.py` finds each chirp on the 4-mic mean (matched filter, sub-sample peak),
fits robot time = offset + rate x block time over all chirps (the Bluetooth latency and the clock drift between
the Pill and the robot's ADC), and reports each chirp's leave-one-out error: what an utterance between chirps is off
by. **All 117 chirps in the 10 blocks were found; the leave-one-out error is at most 0.02 ms** (under a third of one
16 kHz sample). The clock drift is -6.2 to -6.8 ppm (0.4 ms over 1 min). The offset between the Mac's block and the
robot's file is 1.8-4.3 s and changes per block (recorder start-up + Bluetooth latency): the play-start time alone
would have been seconds off. What this does not include is a constant acoustic delay (speaker to mic, ~3 ms for
1 m), which shifts every cut equally and is inside the 0.25 s / 0.4 s margins around each utterance.

**Beamformed audio.** The live front end's MVDR beamformer + echo canceller (`segment.py` `Mvdr`, unchanged) run
offline over each whole block, labelled speech/noise from the playback timeline instead of Silero, channel 4 as the
echo reference: the same mono the live STT gets, minus Silero's labelling errors and the per-turn re-aim.

## 6. Baseline: current STT on the held-out set

`scripts/speech/stt_eval.py` on the Spark: Nemotron run exactly as live (the repo's `NemotronStreamingSTT`,
cache-aware streaming, 560 ms lookahead, fed in its own chunks). WER: the stt_bench normaliser, fillers (uh, um, ...)
not counted either way. Item-name accuracy: the item names said (from `texts.py`) found as whole words in the
hypothesis. Results: `~/roplay-cb/speech/results/stt_*.json` (every row with its hypothesis).

**The gate: held-out speakers and texts, played through the robot (400 utterances, 168 item names).**

| scenario | Nemotron, beam | Nemotron + live boost words, beam | Nemotron, mic 0 raw | Parakeet, beam |
|---|---|---|---|---|
| s5_test: clean, +18 dB over the fans | **WER 4.9 %, items 90.5 %** | 4.8 %, 94.0 % | 4.5 %, 89.3 % | 4.8 %, 90.5 % |
| s5_test_noisy: + babble, SNR 3-12 dB | **WER 45.9 %, items 45.2 %** | 46.5 %, 45.2 % | 35.2 %, 52.4 % | 45.2 %, 56.0 % |
| both | **25.4 %, 67.9 %** | 25.7 %, 69.6 % | 19.9 %, 70.8 % | 25.0 %, 73.2 % |

Noisy test by the babble's SNR (mic 0): under 6 dB WER 60.3 %, 6-9 dB 28.4 %, 9 dB and over 17.8 %.
By category (beam, both blocks): persona names 53.5 %, yes/no 43.8 %, chit-chat 38.5 %, what-it-sees 32.5 %, stop
words 29.5 %, nav 28.8 %, food 27.6 % (food item names 53.3 %), pick 22.0 % (items 74.2 %), the 12-12 lines 23.8 %,
open speech 13.6 %. Typical misses: "Can you nod?" -> "Can you not"; in babble short commands come out empty
("Burnout, stop" -> "", "Is that orange?" -> "").

**The same, the TTS audio itself (no robot): WER 3.5 %, items 95.4 % (96.4 % boosted).** The synthetic speech is
intelligible and its transcripts are right; what the robot adds is the gap.

**Training-split blocks played through the robot (Nemotron, beam / mic 0):**

| block | beam | mic 0 |
|---|---|---|
| s1 fans only, +18 dB | 12.6 % | 13.1 % |
| s1 fans only, +7 dB | 24.0 % | 33.1 % |
| s1 fans only, +2 dB | 66.3 % | 80.6 % |
| s2 babble | 66.3 % | 57.1 % |
| s3 robot talking over (all) | 25.7 % | 206 % |
| s3, robot talking < 1 % of the utterance / 1-50 % / > 50 % | 16.7 / 18.4 / 32.1 % | 16.7 / 169 / 270 % |
| s6 long categories, +18 dB | 2.3 % (items 94.2 %) | 2.6 % |

(s1-s3 are short words: one error in "yes please" is 50 %.)

**Software scenes of the held-out set (Nemotron on the scene audio, no beamformer):** clean room 7.3 %, fan-like 7.9 %,
babble 15.3 %, cafe 18.3 %, mix 58.1 %, robot echo 126.5 % (the robot's words are transcribed as the person's: the
barge-in failure in its purest form).

Reading:
- Clean and loud, the robot hears well (4.9 %): the fans alone cost little at +18 dB. They cost a lot as the person
  gets quieter or farther (24 % at +7 dB, 66 % at +2 dB).
- Babble is the big gap (46 % beam, 35 % mic 0; under 6 dB SNR 60 %), and short commands disappear in it.
- The echo canceller works: with the robot talking, mic 0 is unusable (206 %, the robot's words come out), the beam
  path is 26 %. The fine-tune should learn to ignore what is left.
- In babble the offline beam (oracle speech labels, continuous babble learned into the speech covariance) is worse
  than mic 0. Whether the live front end does the same is worth a check: the fine-tune's eval should keep both inputs.
- The live boost words help item names a little (90.5 -> 94.0 % clean) and nothing in babble.

**The bar for the fine-tune:** on `manifests/test_robot.json` (beam): WER under 25.4 % overall and under 45.9 % in
babble, items over 67.9 %, without losing the clean 4.9 % / 90.5 %; on the training-split robot blocks, s1 at +2 dB
under 66 % and s3 under 26 %.

## 7. Reproduce

On the Spark (`~/roplay-cb/speech`, code synced to `code/`):

```
bash code/scripts/speech/spark_setup.sh          # TTS venv + Qwen3-TTS weights
bash code/scripts/speech/spark_setup_asr.sh      # NeMo venv (venv_asr) + Nemotron
venv/bin/python code/scripts/speech/texts.py --out meta/texts.jsonl --n-train 20000
venv/bin/python code/scripts/speech/speakers.py --out meta/speakers.json
venv/bin/python code/scripts/speech/gen_tts.py --batch 48 --only test,robot,crowd
SPEECH_GPU_FRACTION=0.22 venv/bin/python code/scripts/speech/gen_tts.py --batch 48 --only train --shard 0/2   # and 1/2
venv/bin/python code/scripts/speech/augment.py --split train --copies 2 --workers 6
venv/bin/python code/scripts/speech/augment.py --split test --copies 2 --workers 6
venv/bin/python code/scripts/speech/playback.py
```

On the Mac (robot near, voice process off, the Pill connected):

```
python scripts/speech/run_robot.py --plan pilot --levels 100 80 60 45 30
python scripts/speech/align.py check --rec ~/roplay_data/speech/robot/rec --pb ~/roplay_data/speech/playback
python scripts/speech/run_robot.py --plan full --levels 100 60 45
```

Back on the Spark: `align.py cut --rec robot/rec --pb playback --out robot`, `manifest.py`, then
`venv_asr/bin/python code/scripts/speech/stt_eval.py --set robot|clean|aug [--backend nemotron+boost] [--audio raw0]`.

Speed: Qwen3-TTS VoiceDesign on the GB10 makes ~11x real time with two processes (batch 48, ~24 GB each; one process
is bound by its own Python thread at ~85 % GPU). The default `max_new_tokens` (2048 codec tokens, 164 s) let one
runaway sample hold a whole batch: capped per batch from the text length. Augmentation is CPU only (~0.7 h of scenes
per minute on 5 workers).

## 8. Fine-tune plan (as planned 12-18; result in section 9)

1. **Model:** Nemotron speech streaming 0.6B (the live model), NeMo `speech_to_text_rnnt_bpe` fine-tune from the
   released checkpoint, same tokenizer, the cache-aware streaming config kept (560 ms lookahead, the live setting),
   on the Spark (GB10, ~55 GB share) or the 5090s. Parakeet 0.6B the same way if Nemotron's streaming fine-tune is
   awkward; Whisper only as the re-check.
2. **Data:** `manifests/train.json` (49 h). On top, on the fly in the loader: the robot's real fan / room-tone
   stretches (`robot/noise`, 6 ch: use mic channels or the offline beam of them) at 0-20 dB, and the robot-only echo
   stretches (`robot/echo`) through the echo canceller, replacing the synthetic fan noise. Oversample the
   robot-played training utterances (0.8 h) and the short command words.
3. **Text targets:** as written, punctuation and casing as the model outputs them; fillers kept (the model already
   writes "uh"); "colour" normalised in scoring only.
4. **Guard against forgetting:** the clean TTS set must stay at ~3.5 % and the robot clean set at ~4.9 %. Mix in some
   real (non-synthetic) English speech if the user approves a dataset (see "Needs the user"); synthetic-only
   fine-tuning risks learning the TTS's voice.
5. **Gate:** `stt_eval.py --set robot` (beam and raw0) with the new checkpoint (a `--model` path option is the one
   change needed in `NemotronStreamingSTT`), plus the live latency (no change expected: same architecture). Keep it
   only if both held-out blocks improve and the clean block does not get worse beyond noise.
6. **Then:** re-record a played-through-the-robot held-out set at the far levels (Mac volume 60 / 45) and with the
   robot talking: the current gate has those only on training-split speakers.

## 9. Fine-tune result (12-20, Spark): no overall win, parked

Run: `scripts/speech/finetune/run.sh` on the Spark (venv, numba-cuda + numpy patch for the RNNT loss, loader limited to
1 CPU thread), 5000 steps, lr 3e-5, att_context [70, 6], ~1.55 s/step, 24.6 GB. Mix per cut: 57 % synthetic, 8 % robot,
23 % Common Voice (HF copy `fixie-ai/common_voice_17_0`, CC0; the official copy needs a Mozilla account; user OK'd
12-21), 12 % LibriSpeech train-clean-100 (Granary's HF repo holds transcripts only). Noise: MUSAN + the robot's fan
stretches at 0-20 dB, p 0.4; reverb: OpenSLR 28. Results on the Spark: `~/roplay-cb/speech/finetune/RESULTS.md`,
per-row `finetune/evals/<model>/<set>.json`.

WER % / item-name accuracy %, streaming as live, greedy:

| model | robot clean | robot babble | robot all | raw mic0 all | TTS clean | LibriSpeech | Common Voice |
|---|---|---|---|---|---|---|---|
| released | 4.9 / 90.5 | 45.9 / 45.2 | 25.4 / 67.9 | **19.9 / 70.8** | 3.5 | 2.8 | 15.4 |
| step 1000 (best by robot all) | 3.0 / 91.7 | 50.6 / 44.0 | 26.8 / 67.9 | 26.9 / 67.3 | 2.0 | 2.9 | 14.3 |
| final (5000) | 2.1 / 92.9 | 52.5 / 42.9 | 27.3 / 67.9 | 27.2 / 64.9 | 1.3 | 3.0 | 13.9 |

**Why babble got worse (12-21 analysis):** the babble errors are almost all deletions, not background words written
down. Babble, speech >= 5 dB SNR: released 29 % deleted / 7.6 % substituted / 1.0 % inserted; final 42 % / 2.4 % / 0.0 %.
Below 5 dB the fine-tuned model writes ~a quarter of the words (released ~40 %). The software scenes (57 % of the mix)
put 3-20 crowd voices 2-6 m away in a simulated room with the target near, so the model learned "distant reverberant
voice = background". The robot test plays target and babble from the same loudspeaker, so the target sounds as
distant as the crowd and is dropped. The test is itself unrealistic for real use (a near person, a crowd elsewhere),
which may also be why the beamformer loses to raw mic 0 there.

**If resumed (parked 12-21 by the user's focus on cycle time):** (1) re-test with babble from a second loudspeaker
elsewhere in the room; (2) record babble-only through the robot and mix it in software with the robot-recorded clean
utterances (real room + mic transfer); (3) feed raw mic 0 if it still wins. The cheapest candidate win today is raw
mic 0 into the released model (25.4 -> 19.9 % on this test), pending (1). Nothing deployed.

## 10. Needs the user (resolved)

- Datasets: approved 12-18 (OpenSLR 28, MUSAN noise, ~100 h Common Voice, a LibriSpeech/Granary slice; not DEMAND);
  Common Voice HF copy OK'd 12-21.
- Thor copy of the recordings deleted 12-20 (all files on the Mac and the Spark). The Spark's @reboot line removed 12-21.
