"""Pull meta/info.json (the annotations) out of AgiBotWorld2026 tar shards without downloading them.

    python abw_tar_meta.py <repo_path_of_tar> [...] --out <dir>

Streams the .tar.gz over HTTP and stops as soon as meta/info.json has been read (the shards put
data/*.parquet, then meta/, then videos/; we never fetch the videos). Writes
<out>/<task>/<tarname>.info.json and prints the bytes read per shard.
"""
import argparse
import json
import tarfile
from pathlib import Path

import requests
from huggingface_hub import get_token, hf_hub_url

REPO = "agibot-world/AgiBotWorld2026"


class Counting:
    def __init__(self, raw):
        self.raw, self.n = raw, 0

    def read(self, k=-1):
        b = self.raw.read(k)
        self.n += len(b)
        return b


def one(path: str, out: Path) -> dict:
    task = next(p for p in path.split("/") if p.startswith("task_"))
    dst = out / task / (Path(path).name.replace(".tar.gz", "") + ".info.json")
    if dst.exists():
        return {"path": path, "skipped": True}
    url = hf_hub_url(REPO, path, repo_type="dataset")
    r = requests.get(url, headers={"Authorization": f"Bearer {get_token()}"}, stream=True, timeout=60)
    r.raise_for_status()
    src = Counting(r.raw)
    got = {}
    with tarfile.open(fileobj=src, mode="r|gz") as tf:
        for m in tf:
            name = m.name
            if name.endswith("meta/info.json") or name.endswith("meta/episodes.jsonl") or name.endswith("meta/tasks.jsonl"):
                got[Path(name).name] = tf.extractfile(m).read()
            if "/videos/" in name and "info.json" in got:
                break
            if len(got) == 3:
                break
    r.close()
    dst.parent.mkdir(parents=True, exist_ok=True)
    if "info.json" in got:
        dst.write_bytes(got["info.json"])
    for k in ("episodes.jsonl", "tasks.jsonl"):
        if k in got:
            dst.with_name(dst.name.replace(".info.json", "." + k)).write_bytes(got[k])
    return {"path": path, "mb_read": round(src.n / 1e6, 1), "found": sorted(got)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    for p in a.paths:
        try:
            print(json.dumps(one(p, Path(a.out))), flush=True)
        except Exception as e:  # noqa: BLE001 - one bad shard doesn't stop the inventory
            print(json.dumps({"path": p, "error": repr(e)}), flush=True)
