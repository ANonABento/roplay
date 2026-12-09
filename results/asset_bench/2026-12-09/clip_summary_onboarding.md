
## hot3d_ref: 330 frame-items, 33 clip-items, 33 clips, 33 items

### hot3d_ref: single frames, by what the frame selection measures (tuning half: 17 clips)

| group | n | dim err median / P90 mm | worst dim median / P90 mm | dims within 5 / 10 mm | all 3 within 5 / 10 mm | depth scale off by: median / P90 |
|---|---|---|---|---|---|---|
| all frames with a fit (tuning half) | 170 | 17.2 / 57.1 | 29.7 / 70.0 | 16% / 30% | 1% / 4% | 0.215 / 0.411 |
| hand contact 0%-0% | 170 | 17.2 / 57.1 | 29.7 / 70.0 | 16% / 30% | 1% / 4% | 0.215 / 0.411 |
| hand contact 0%-5% | 0 | | | | | |
| hand contact 5%-15% | 0 | | | | | |
| hand contact 15%-40% | 0 | | | | | |
| hand contact 40%-100% | 0 | | | | | |
| cut off by the image edge | 3 | 51.2 / 82.4 | 71.7 / 114.3 | 22% / 33% | 0% / 0% | 0.303 / 0.410 |
| whole in the image | 167 | 17.1 / 56.1 | 29.5 / 67.3 | 16% / 30% | 1% / 4% | 0.212 / 0.409 |
| resting on a seen plane | 159 | 16.3 / 52.7 | 28.0 / 65.3 | 17% / 31% | 1% / 4% | 0.207 / 0.414 |
| not resting | 11 | 36.6 / 70.9 | 61.7 / 98.1 | 6% / 15% | 0% / 0% | 0.272 / 0.370 |
| truth: moving | 0 | | | | | |
| truth: still | 170 | 17.2 / 57.1 | 29.7 / 70.0 | 16% / 30% | 1% / 4% | 0.215 / 0.411 |
| hand-free, whole, angular size 0-0.008 sr | 0 | | | | | |
| hand-free, whole, angular size 0.008-0.03 sr | 52 | 10.9 / 26.2 | 20.5 / 33.0 | 27% / 47% | 2% / 8% | 0.152 / 0.243 |
| hand-free, whole, angular size 0.03-0.06 sr | 49 | 13.2 / 40.0 | 26.8 / 58.1 | 17% / 33% | 0% / 6% | 0.200 / 0.355 |
| hand-free, whole, angular size 0.06-9 sr | 66 | 31.2 / 70.3 | 52.7 / 91.2 | 7% / 13% | 0% / 0% | 0.279 / 0.481 |
| hand contact at or under 15% (the rule) | 170 | 17.2 / 57.1 | 29.7 / 70.0 | 16% / 30% | 1% / 4% | 0.215 / 0.411 |
| hand contact over 15% | 0 | | | | | |
| ALL clips: frames the selection keeps | 324 | 16.1 / 49.4 | 27.8 / 69.9 | 16% / 33% | 1% / 7% | 0.186 / 0.430 |
| ALL clips: frames the selection rejects | 6 | 49.7 / 76.0 | 71.9 / 103.6 | 17% / 33% | 0% / 0% | 0.260 / 0.444 |

Of the 324 kept frames, 0 are of an item that is in fact moving (truth); of the 6 rejected, 0 are.

### hot3d_ref: before / after

Clip-items with an estimate: 33 of 33 (100%); the rest say "not enough good frames". Items covered: 33 of 33. Frames used per estimate: median 10.

| group | n | dim err median / P90 mm | worst dim median / P90 mm | dims within 5 / 10 mm | all 3 within 5 / 10 mm |
|---|---|---|---|---|---|
| before: one frame (the clip's first), every clip-item | 33 | 12.0 / 36.5 | 24.0 / 45.2 | 25% / 45% | 3% / 18% |
| before: every single frame | 330 | 16.1 / 53.8 | 28.0 / 71.7 | 16% / 33% | 1% / 7% |
| before: the clip's first frame, clip-items that get an estimate | 33 | 12.0 / 36.5 | 24.0 / 45.2 | 25% / 45% | 3% / 18% |
| median over all the clip's frames (no selection) | 33 | 15.8 / 42.7 | 22.8 / 61.2 | 16% / 38% | 0% / 15% |
| median over all frames, clip-items that get an estimate | 33 | 15.8 / 42.7 | 22.8 / 61.2 | 16% / 38% | 0% / 15% |
| AFTER: clip estimate (selection + median) | 33 | 15.8 / 41.1 | 22.8 / 58.9 | 19% / 37% | 3% / 9% |
| AFTER, held-out half of the clips | 16 | 11.9 / 41.3 | 21.9 / 47.8 | 17% / 40% | 6% / 19% |
| AFTER, tuning half | 17 | 16.7 / 39.5 | 25.0 / 60.8 | 22% / 35% | 0% / 0% |
| AFTER, truth round | 5 | 15.8 / 35.7 | 28.2 / 52.5 | 7% / 27% | 0% / 0% |
| AFTER, truth boxy | 10 | 16.4 / 31.3 | 22.3 / 41.7 | 17% / 30% | 0% / 0% |
| AFTER, truth irregular | 18 | 11.7 / 46.7 | 21.7 / 59.1 | 24% / 44% | 6% / 17% |
| same clip estimate on truth depth (upper bound) | 33 | 4.4 / 16.0 | 9.0 / 29.8 | 56% / 81% | 33% / 58% |
| truth depth, clip-items that get a MoGe estimate | 33 | 4.4 / 16.0 | 9.0 / 29.8 | 56% / 81% | 33% / 58% |
| AFTER, per item (median of its clips' estimates) | 33 | 15.8 / 41.1 | 22.8 / 58.9 | 19% / 37% | 3% / 9% |
| before, per item (median of all its single frames) | 33 | 15.8 / 42.7 | 22.8 / 61.2 | 16% / 38% | 0% / 15% |

Reported spread (largest of the three, robust SD across frames): median 16.1 mm, P90 42.1 mm. Worst-dimension error where the spread is below its median: 18.5 mm; above: 37.7 mm. Share of clip-items whose worst error is within 2 x the spread: 61% (the spread is frame-to-frame agreement; a scale error common to all frames is not in it).
Class agrees with the truth mesh's class: clip estimate 64% (n 33); single frames 56% (n 330).

### hot3d_ref: scale anchors (MoGe depth / truth depth under the item's mask, after each anchor)


**no anchor** (frames where the anchor exists: 330 of 330)

| frames | n | scale median (1 = right) | P10 / P90 | off by: median / P90 | within 5 % / 10 % |
|---|---|---|---|---|---|
| all: no anchor, same frames | 330 | 1.188 | 1.021 / 1.437 | 0.188 / 0.437 | 13% / 26% |
| all: with the anchor | 330 | 1.188 | 1.021 / 1.437 | 0.188 / 0.437 | 13% / 26% |
| near (< 0.45 m): no anchor, same frames | 238 | 1.231 | 1.043 / 1.479 | 0.231 / 0.479 | 10% / 18% |
| near (< 0.45 m): with the anchor | 238 | 1.231 | 1.043 / 1.479 | 0.231 / 0.479 | 10% / 18% |
| handled (moving or hand on it): no anchor, same frames | 11 | 1.364 | 1.175 / 1.439 | 0.364 / 0.439 | 0% / 0% |
| handled (moving or hand on it): with the anchor | 11 | 1.364 | 1.175 / 1.439 | 0.364 / 0.439 | 0% / 0% |
| still and hand-free (truth): no anchor, same frames | 319 | 1.184 | 1.017 / 1.432 | 0.184 / 0.432 | 14% / 27% |
| still and hand-free (truth): with the anchor | 319 | 1.184 | 1.017 / 1.432 | 0.184 / 0.432 | 14% / 27% |
| frames the selection keeps: no anchor, same frames | 324 | 1.186 | 1.023 / 1.430 | 0.186 / 0.430 | 13% / 26% |
| frames the selection keeps: with the anchor | 324 | 1.186 | 1.023 / 1.430 | 0.186 / 0.430 | 13% / 26% |

**support-plane height (true camera height above the table known)** (frames where the anchor exists: 0 of 330)

| frames | n | scale median (1 = right) | P10 / P90 | off by: median / P90 | within 5 % / 10 % |
|---|---|---|---|---|---|
| all: no anchor, same frames | 0 | | | | |
| all: with the anchor | 0 | | | | |
| near (< 0.45 m): no anchor, same frames | 0 | | | | |
| near (< 0.45 m): with the anchor | 0 | | | | |
| handled (moving or hand on it): no anchor, same frames | 0 | | | | |
| handled (moving or hand on it): with the anchor | 0 | | | | |
| still and hand-free (truth): no anchor, same frames | 0 | | | | |
| still and hand-free (truth): with the anchor | 0 | | | | |
| frames the selection keeps: no anchor, same frames | 0 | | | | |
| frames the selection keeps: with the anchor | 0 | | | | |

**support-plane height, one scale per clip (the library's anchor: median over good resting frames)** (frames where the anchor exists: 0 of 330)

| frames | n | scale median (1 = right) | P10 / P90 | off by: median / P90 | within 5 % / 10 % |
|---|---|---|---|---|---|
| all: no anchor, same frames | 0 | | | | |
| all: with the anchor | 0 | | | | |
| near (< 0.45 m): no anchor, same frames | 0 | | | | |
| near (< 0.45 m): with the anchor | 0 | | | | |
| handled (moving or hand on it): no anchor, same frames | 0 | | | | |
| handled (moving or hand on it): with the anchor | 0 | | | | |
| still and hand-free (truth): no anchor, same frames | 0 | | | | |
| still and hand-free (truth): with the anchor | 0 | | | | |
| frames the selection keeps: no anchor, same frames | 0 | | | | |
| frames the selection keeps: with the anchor | 0 | | | | |

**known item, ideal (the still other items' true depth scale in the same frame)** (frames where the anchor exists: 0 of 330)

| frames | n | scale median (1 = right) | P10 / P90 | off by: median / P90 | within 5 % / 10 % |
|---|---|---|---|---|---|
| all: no anchor, same frames | 0 | | | | |
| all: with the anchor | 0 | | | | |
| near (< 0.45 m): no anchor, same frames | 0 | | | | |
| near (< 0.45 m): with the anchor | 0 | | | | |
| handled (moving or hand on it): no anchor, same frames | 0 | | | | |
| handled (moving or hand on it): with the anchor | 0 | | | | |
| still and hand-free (truth): no anchor, same frames | 0 | | | | |
| still and hand-free (truth): with the anchor | 0 | | | | |
| frames the selection keeps: no anchor, same frames | 0 | | | | |
| frames the selection keeps: with the anchor | 0 | | | | |

**known item, realistic (other items' clip estimates vs their known sizes; median over them)** (frames where the anchor exists: 0 of 330)

| frames | n | scale median (1 = right) | P10 / P90 | off by: median / P90 | within 5 % / 10 % |
|---|---|---|---|---|---|
| all: no anchor, same frames | 0 | | | | |
| all: with the anchor | 0 | | | | |
| near (< 0.45 m): no anchor, same frames | 0 | | | | |
| near (< 0.45 m): with the anchor | 0 | | | | |
| handled (moving or hand on it): no anchor, same frames | 0 | | | | |
| handled (moving or hand on it): with the anchor | 0 | | | | |
| still and hand-free (truth): no anchor, same frames | 0 | | | | |
| still and hand-free (truth): with the anchor | 0 | | | | |
| frames the selection keeps: no anchor, same frames | 0 | | | | |
| frames the selection keeps: with the anchor | 0 | | | | |

**Clip estimate with each anchor applied** (clip-items where both exist)

| group | n | dim err median / P90 mm | worst dim median / P90 mm | dims within 5 / 10 mm | all 3 within 5 / 10 mm |
|---|---|---|---|---|---|
| plane height (per clip): without | 0 | | | | |
| plane height (per clip): with | 0 | | | | |
| known item, realistic: without | 0 | | | | |
| known item, realistic: with | 0 | | | | |
| camera poses: without | 0 | | | | |
| camera poses: with | 0 | | | | |
| perfect scale (the item's own true depth scale; the bound for any anchor): without | 33 | 15.8 / 41.1 | 22.8 / 58.9 | 19% / 37% | 3% / 9% |
| perfect scale (the item's own true depth scale; the bound for any anchor): with | 33 | 5.4 / 20.4 | 9.7 / 30.0 | 46% / 75% | 21% / 52% |

### hot3d_ref: shape (clip-items with an estimate, n 33)

| group | n | dim err median / P90 mm | worst dim median / P90 mm | dims within 5 / 10 mm | all 3 within 5 / 10 mm | class agrees |
|---|---|---|---|---|---|---|
| frames' majority class picks the completion | 33 | 16.7 / 42.8 | 22.9 / 61.2 | 15% / 34% | 3% / 9% | 64% |
| clip's median residuals, single-frame rule | 33 | 16.7 / 42.8 | 22.9 / 61.2 | 13% / 33% | 0% / 6% | 58% |
| cylinder completion only if over 80% of frames say round (the library's rule) | 33 | 15.8 / 41.1 | 22.8 / 58.9 | 19% / 37% | 3% / 9% | |
| always the box completion | 33 | 13.4 / 39.7 | 22.8 / 58.9 | 20% / 40% | 3% / 9% | |
| always the cylinder completion | 33 | 25.3 / 70.0 | 40.7 / 127.6 | 7% / 18% | 0% / 0% | |
| the better of the two per clip-item (bound: a perfect class call) | 33 | 14.9 / 40.8 | 22.8 / 58.9 | 19% / 38% | 3% / 9% | |
| truth round: majority class | 5 | 18.8 / 38.6 | 27.7 / 52.8 | 7% / 20% | 0% / 0% |
| truth round: always box | 5 | 15.8 / 35.7 | 28.2 / 52.5 | 7% / 27% | 0% / 0% |
| truth boxy: majority class | 10 | 16.7 / 31.3 | 22.4 / 41.7 | 13% / 27% | 0% / 0% |
| truth boxy: always box | 10 | 16.4 / 31.3 | 22.3 / 41.7 | 17% / 30% | 0% / 0% |
| truth irregular: majority class | 18 | 17.0 / 47.1 | 23.4 / 87.5 | 19% / 43% | 6% / 17% |
| truth irregular: always box | 18 | 10.1 / 40.4 | 21.7 / 59.1 | 26% / 50% | 6% / 17% |

| primitive kept for the clip-item | n | Chamfer median / P90 mm |
|---|---|---|
| majority class primitive | 33 | 12.5 / 24.2 |
| always the box | 33 | 12.7 / 25.9 |
| always the cylinder | 33 | 16.3 / 41.5 |
| lower residual of the two | 33 | 11.2 / 24.2 |
| better of the two (bound) | 33 | 11.2 / 24.2 |
