"""Synthetic speakers for the speech data: Qwen3-TTS VoiceDesign descriptions (no cloning of any real person).

    python scripts/speech/speakers.py --out speakers.json [--n-train 180 --n-test 36 --seed 1218]

Each speaker = accent x age band x gender x timbre, written as one VoiceDesign instruction. Per utterance a speaking
style is added (calm, fast, hesitant, quiet, raised, ...) by gen_tts.py. Test speakers are drawn after the training
ones with their own seed and never share (accent, age, gender, timbre) with a training speaker.
"""

from __future__ import annotations

import argparse
import json
import random

ACCENTS = {  # id -> phrase used in the design (English spoken with ...)
    "us_general": "a General American accent",
    "us_south": "a Southern American accent from Texas",
    "us_newyork": "a New York City accent",
    "us_boston": "a Boston accent",
    "us_midwest": "a Midwestern American accent from Minnesota",
    "us_california": "a relaxed Californian accent",
    "us_aave": "an African American Vernacular English accent from Atlanta",
    "british_rp": "a standard Southern British (RP) accent",
    "british_london": "a London Cockney-tinged accent",
    "british_north": "a Northern English accent from Manchester",
    "irish": "an Irish accent from Dublin",
    "scottish": "a Scottish accent from Glasgow",
    "welsh": "a Welsh accent",
    "australian": "a broad Australian accent",
    "newzealand": "a New Zealand accent",
    "canadian": "a Canadian accent",
    "south_african": "a South African accent",
    "indian": "an Indian English accent",
    "indian_south": "a South Indian English accent from Chennai",
    "pakistani": "a Pakistani English accent",
    "korean": "a Korean accent (a native Korean speaker speaking English)",
    "chinese": "a Mandarin Chinese accent (a native Mandarin speaker speaking English)",
    "cantonese": "a Hong Kong Cantonese accent",
    "japanese": "a Japanese accent (a native Japanese speaker speaking English)",
    "vietnamese": "a Vietnamese accent",
    "spanish": "a Spanish accent from Madrid",
    "mexican": "a Mexican Spanish accent",
    "latam": "a Colombian Spanish accent",
    "brazilian": "a Brazilian Portuguese accent",
    "french": "a French accent",
    "german": "a German accent",
    "italian": "an Italian accent",
    "russian": "a Russian accent",
    "polish": "a Polish accent",
    "nigerian": "a Nigerian English accent",
    "kenyan": "a Kenyan English accent",
    "ghanaian": "a Ghanaian English accent",
    "filipino": "a Filipino English accent",
    "middle_east_arabic": "an Arabic accent from Lebanon",
    "gulf_arabic": "a Gulf Arabic accent",
    "persian": "a Persian (Iranian) accent",
    "turkish": "a Turkish accent",
    "israeli": "an Israeli Hebrew accent",
    "indonesian": "an Indonesian accent",
    "thai": "a Thai accent",
    "jamaican": "a Jamaican accent",
}
AGES = {  # band -> (description options, weight)
    "child": (["an eight-year-old", "a ten-year-old", "a seven-year-old"], 1),
    "teen": (["a fourteen-year-old", "a sixteen-year-old teenage"], 1),
    "young": (["a twenty-two-year-old", "a young adult in their mid twenties", "a twenty-eight-year-old"], 3),
    "adult": (["a thirty-five-year-old", "a forty-year-old", "a middle-aged"], 3),
    "older": (["a fifty-eight-year-old", "a sixty-five-year-old", "an older"], 2),
    "elderly": (["a seventy-eight-year-old elderly", "an eighty-year-old elderly"], 1),
}
GENDERS = {"female": ("woman", "girl"), "male": ("man", "boy")}
TIMBRES = ["a warm, medium-pitched voice", "a deep, resonant voice", "a bright, high-pitched voice",
           "a slightly raspy voice", "a soft, breathy voice", "a nasal voice", "a husky, low voice",
           "a clear, crisp voice", "a thin, light voice", "a gravelly voice", "a smooth, rich voice",
           "a slightly hoarse voice"]
STYLES = {  # style id -> instruction appended per utterance, weight
    "calm": ("Speaking calmly at a normal pace, as if talking to a robot across a table.", 4),
    "fast": ("Speaking quickly and casually, words running together.", 2),
    "slow": ("Speaking slowly and clearly, carefully pronouncing each word.", 1),
    "hesitant": ("Speaking hesitantly, unsure, with pauses and fillers.", 2),
    "quiet": ("Speaking quietly, almost under their breath, low volume.", 1),
    "raised": ("Speaking loudly with a raised voice, as if over noise in a busy room.", 2),
    "impatient": ("Speaking impatiently and a bit irritated, clipped and emphatic.", 1),
    "cheerful": ("Speaking cheerfully and friendly, with a smile.", 1),
    "tired": ("Speaking in a tired, flat, low-energy way.", 1),
}


def design(acc: str, age_band: str, gender: str, timbre: str, r: random.Random) -> str:
    age = r.choice(AGES[age_band][0])
    noun = GENDERS[gender][1 if age_band == "child" else 0]
    if age_band == "teen":
        noun = "girl" if gender == "female" else "boy"
    return f"{age[0].upper() + age[1:]} {noun} with {timbre}, speaking English with {ACCENTS[acc]}."


def make(n_train: int, n_test: int, seed: int) -> list:
    r = random.Random(seed)
    accs, bands = list(ACCENTS), list(AGES)
    bw = [AGES[b][1] for b in bands]
    out, used = [], set()

    def draw(split, i, acc):
        while True:
            band, g, tb = r.choices(bands, bw)[0], r.choice(list(GENDERS)), r.choice(TIMBRES)
            key = (acc, band, g, tb)
            if key not in used:
                used.add(key)
                return {"id": f"{'sp' if split == 'train' else 'ht'}{i:03d}", "split": split, "accent": acc,
                        "age": band, "gender": g, "timbre": tb, "design": design(acc, band, g, tb, r)}
    # every accent at least ~3 times in training, round-robin then random
    for i in range(n_train):
        out.append(draw("train", i, accs[i % len(accs)] if i < 3 * len(accs) else r.choice(accs)))
    rt = random.Random(seed + 7)
    for i in range(n_test):
        out.append(draw("test", i, accs[rt.randrange(len(accs))] if i >= len(accs) else accs[(i * 7) % len(accs)]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-train", type=int, default=180)
    ap.add_argument("--n-test", type=int, default=36)
    ap.add_argument("--seed", type=int, default=1218)
    a = ap.parse_args()
    sp = make(a.n_train, a.n_test, a.seed)
    json.dump({"speakers": sp, "styles": {k: v[0] for k, v in STYLES.items()},
               "style_weights": {k: v[1] for k, v in STYLES.items()}}, open(a.out, "w"), indent=1)
    from collections import Counter
    for split in ("train", "test"):
        s = [x for x in sp if x["split"] == split]
        print(split, len(s), "accents", len({x["accent"] for x in s}), dict(Counter(x["age"] for x in s)),
              dict(Counter(x["gender"] for x in s)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
