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

RESULTS_COUNTS

## 5. Robot recordings (12-18, 01:09-ROBOT_END)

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

ROBOT_BLOCKS

**Alignment.** Every block has a 0.4 s log chirp (400-6000 Hz) at the start, about every 30 s between utterances,
and at the end. `scripts/speech/align.py` finds each chirp on the 4-mic mean (matched filter, sub-sample peak),
fits robot time = offset + rate x block time over all chirps (the Bluetooth latency and the clock drift between
the Pill and the robot's ADC), and reports each chirp's leave-one-out error: what an utterance between chirps is off
by. ALIGN_RESULT

**Beamformed audio.** The live front end's MVDR beamformer + echo canceller (`segment.py` `Mvdr`, unchanged) run
offline over each whole block, labelled speech/noise from the playback timeline instead of Silero, channel 4 as the
echo reference: the same mono the live STT gets, minus Silero's labelling errors and the per-turn re-aim.

## 6. Baseline: current STT on the held-out set

BASELINE

## 7. Reproduce

On the Spark (`~/roplay-cb/speech`, code synced to `code/`):

```
bash code/scripts/speech/spark_setup.sh          # TTS venv + Qwen3-TTS weights
bash code/scripts/speech/spark_setup_asr.sh      # NeMo venv (venv_asr) + Nemotron
venv/bin/python code/scripts/speech/texts.py --out meta/texts.jsonl --n-train N_TRAIN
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

## 8. Fine-tune plan (next job)

FINETUNE
