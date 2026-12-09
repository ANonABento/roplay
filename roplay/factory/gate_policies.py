"""TEST-ONLY policies for the factory gate (roplay/factory/gate.py), in the student's episode format.

Neither is a skill anyone should register for real use: they exist so the gate can be tested without a trained
student.

- `ReplayPolicy`: plays back the recorded teacher episode of the same (seed, item, tables) from a teacher dataset
  (the manifest's `weights` = the dataset folder), its `action` rows 0 .. T-2, as `replay.replay_episode` does,
  but through the registry's policy runner and guard. It reads `info["seed"]`, which a real student must not.
  Each call returns the rows from the frame's `frame_index` on, so it also replays at 30 Hz with chunks asked for
  ahead under latency. Expected: the gate passes it wherever the teacher passed.
- `ReplayEpisode`: the same, for one episode named by its index (a teleop dataset has many episodes per layout, so
  the seed does not name one). Used by the learned gate's replay audit (roplay/factory/teleop/stages.py).
- `DoNothingPolicy`: holds still for one second and then says it is done, ok=True. Expected: the gate fails it,
  because the gate judges the twin's state, not the policy's claim.

    from roplay.factory.gate import student_manifest
    m = student_manifest("replay_teacher", "roplay.factory.gate_policies:ReplayPolicy", weights=".../dataset")
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from roplay.factory.episodes.dataset import FORMAT, EpisodeDataset


class ReplayPolicy:
    obs_format = FORMAT

    def __init__(self, manifest=None, dataset: Optional[str] = None):
        root = dataset or (manifest.weights if manifest is not None else None)
        if not root:
            raise ValueError("ReplayPolicy needs a teacher dataset (the manifest's weights)")
        self.ds = EpisodeDataset(root)
        spec = getattr(manifest, "policy", None)
        self.horizon = int(spec.horizon) if spec else 10
        self.execute = int(spec.execute) if spec else 10
        self.A = np.zeros((0, 21), np.float32)
        self.p = 0

    def reset(self, info: Dict[str, Any]) -> None:
        tables = info.get("tables", "demo")
        for i, e in enumerate(self.ds.episodes):
            if int(e["seed"]) == int(info["seed"]) and e["item"] == info["item"] and e.get("tables", "demo") == tables:
                self.load_actions(i)
                return
        raise LookupError(f"no recorded teacher episode for seed {info['seed']} {info['item']} ({tables} tables) "
                          f"in {self.ds.root}")

    def load_actions(self, i: int) -> None:
        self.A = self.ds.load(i, images=False)["action"][:-1]  # 0 .. T-2: ends at the last recorded sample
        self.p = 0

    def act(self, frame: Dict[str, Any]) -> Dict[str, Any]:
        # indexed by the frame's own step (policy time x fps), not by a call count: with chunks asked for ahead
        # under latency, the runner decides when each call is made; the rows still follow the recording's clock.
        # (Synchronous runs ask at 0, execute, 2 x execute ...: the same rows as before.)
        self.p = int(frame.get("frame_index", self.p))
        q = self.A[self.p:self.p + self.horizon]
        done = self.p + self.horizon >= len(self.A)
        self.p += self.execute
        return {"action": q, "done": done, "ok": True, "say": "Replayed the teacher's episode."}


class ReplayEpisode(ReplayPolicy):
    """ReplayPolicy for one episode of the dataset, by index (whatever seed the case names)."""

    def __init__(self, manifest=None, dataset: Optional[str] = None, episode: int = 0):
        super().__init__(manifest, dataset)
        self.episode = int(episode)

    def reset(self, info: Dict[str, Any]) -> None:
        self.load_actions(self.episode)


class DoNothingPolicy:
    obs_format = FORMAT

    def __init__(self, manifest=None, hold_steps: int = 10):
        spec = getattr(manifest, "policy", None)
        self.hold = min(int(hold_steps), int(spec.horizon) if spec else hold_steps)

    def reset(self, info: Dict[str, Any]) -> None:
        pass

    def act(self, frame: Dict[str, Any]) -> Dict[str, Any]:
        here = np.asarray(frame["observation.commanded"], np.float32)
        return {"action": np.repeat(here[None], self.hold, 0), "done": True, "ok": True, "say": "Done."}
