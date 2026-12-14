# Parked work (decided, not dropped)

- **Seen-obstacle pooling at 3 cm** (PR #2, commit 01fbe1b, eyes). It's stricter: can-sized obstacles are no longer dropped when the voxel grid coarsens. It replaces the B1-tuned voxel code and may run box merging up to 64x per look with more than 60 boxes. Port it only after timing it on saved looks on the Thor and running the look bench. Parked 12-09.
- **Streamed motion** (branch `streamed-motion`, behind ROPLAY_STREAMED). Parked by the user 12-06.
- **Session lock release between tools** (PR #2 `_idle`). Not wanted: the flow is END SESSION, then RESET (user 12-09).
