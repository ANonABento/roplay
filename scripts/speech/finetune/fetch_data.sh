#!/usr/bin/env bash
# External data for the Nemotron streaming fine-tune (user-approved 12-18, only these):
#   OpenSLR 28 RIRs (Apache-2.0), MUSAN noise only (CC-BY-4.0; music/speech never written to disk),
#   LibriSpeech train-clean-100 + test-clean (CC-BY-4.0), Common Voice 17 English (CC0) from the ungated
#   Hugging Face copy fixie-ai/common_voice_17_0 (the official copy moved to the Mozilla Data Collective, login).
# Idempotent: each source leaves a .done marker.  Runs on the Spark:
#   nohup bash ~/roplay-cb/speech/code/scripts/speech/finetune/fetch_data.sh > ~/roplay-cb/speech/logs/fetch.log 2>&1 &
set -uo pipefail
R=${ROPLAY_SPEECH:-$HOME/roplay-cb/speech}
X=$R/ext
mkdir -p "$X"
cd "$X"
CV_SHARDS=${CV_SHARDS:-16}   # of 90 English train shards (~0.49 GB, ~12k clips each); ~100 h is sampled from them

get() {  # openslr path -> stdout, retrying. The ELDA mirror ran ~9 MB/s from the Spark, www.openslr.org ~0.3 MB/s
  curl -fsSL --retry 5 --retry-delay 10 "https://openslr.elda.org/resources/$1" ||
    curl -fsSL --retry 5 --retry-delay 10 "https://www.openslr.org/resources/$1"
}

(
  [ -f rirs.done ] || { get 28/rirs_noises.zip > rirs_noises.zip && unzip -q -o rirs_noises.zip && rm rirs_noises.zip && touch rirs.done && echo "rirs ok"; }
) &
(
  [ -f musan.done ] || { get 17/musan.tar.gz | tar xz musan/noise && touch musan.done && echo "musan noise ok"; }
) &
(
  for s in train-clean-100 test-clean; do
    [ -f ls_$s.done ] || { get 12/$s.tar.gz | tar xz && touch ls_$s.done && echo "librispeech $s ok"; }
  done
) &
(
  [ -f cv.done ] || { "$R/venv_asr/bin/python" -I - "$X/cv17" "$CV_SHARDS" <<'EOF' && touch cv.done && echo "cv ok"; }
import sys
from huggingface_hub import snapshot_download
dst, n = sys.argv[1], int(sys.argv[2])
pats = [f"en/train-{i:05d}-of-00090.parquet" for i in range(0, 90, max(1, 90 // n))][:n] + ["en/test-00000-of-00019.parquet"]
snapshot_download("fixie-ai/common_voice_17_0", repo_type="dataset", allow_patterns=pats, local_dir=dst, max_workers=4)
EOF
) &
wait
ls "$X"/*.done
du -sh "$X"/* 2>/dev/null
