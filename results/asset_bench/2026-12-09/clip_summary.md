
## dexycb: 3846 frame-items, 390 clip-items, 100 clips, 20 items

### dexycb: single frames, by what the frame selection measures (tuning half: 50 clips)

| group | n | dim err median / P90 mm | worst dim median / P90 mm | dims within 5 / 10 mm | all 3 within 5 / 10 mm | depth scale off by: median / P90 |
|---|---|---|---|---|---|---|
| all frames with a fit (tuning half) | 1868 | 14.7 / 55.9 | 33.0 / 89.4 | 20% / 36% | 3% / 11% | 0.084 / 0.203 |
| hand contact 0%-0% | 1399 | 13.6 / 50.7 | 30.5 / 84.7 | 21% / 38% | 3% / 12% | 0.082 / 0.193 |
| hand contact 0%-5% | 36 | 17.8 / 59.1 | 37.8 / 101.9 | 15% / 31% | 3% / 8% | 0.103 / 0.176 |
| hand contact 5%-15% | 96 | 16.9 / 56.6 | 38.7 / 84.9 | 22% / 35% | 6% / 11% | 0.076 / 0.170 |
| hand contact 15%-40% | 209 | 25.1 / 73.4 | 45.0 / 100.0 | 11% / 23% | 1% / 4% | 0.113 / 0.292 |
| hand contact 40%-100% | 128 | 17.9 / 66.1 | 36.8 / 89.9 | 18% / 35% | 0% / 10% | 0.071 / 0.234 |
| cut off by the image edge | 226 | 23.4 / 86.9 | 44.8 / 112.5 | 15% / 28% | 2% / 8% | 0.072 / 0.194 |
| whole in the image | 1642 | 14.2 / 53.1 | 31.9 / 80.2 | 20% / 37% | 3% / 11% | 0.086 / 0.205 |
| resting on a seen plane | 1137 | 13.5 / 51.2 | 30.0 / 77.5 | 21% / 38% | 3% / 11% | 0.086 / 0.193 |
| not resting | 731 | 18.2 / 65.8 | 38.8 / 102.2 | 18% / 33% | 4% / 11% | 0.081 / 0.220 |
| truth: moving | 265 | 22.8 / 75.0 | 44.6 / 94.5 | 13% / 27% | 1% / 5% | 0.107 / 0.272 |
| truth: still | 1603 | 14.1 / 51.7 | 31.4 / 86.7 | 21% / 37% | 3% / 12% | 0.082 / 0.191 |
| hand-free, whole, angular size 0-0.008 sr | 606 | 12.0 / 44.9 | 23.2 / 77.5 | 26% / 44% | 4% / 14% | 0.081 / 0.174 |
| hand-free, whole, angular size 0.008-0.03 sr | 599 | 13.7 / 49.3 | 30.8 / 72.9 | 18% / 36% | 3% / 12% | 0.086 / 0.218 |
| hand-free, whole, angular size 0.03-0.06 sr | 124 | 22.3 / 56.0 | 41.9 / 66.1 | 17% / 30% | 6% / 10% | 0.097 / 0.156 |
| hand-free, whole, angular size 0.06-9 sr | 0 | | | | | |
| hand contact at or under 15% (the rule) | 1531 | 13.8 / 51.4 | 31.3 / 85.5 | 21% / 38% | 4% / 12% | 0.082 / 0.191 |
| hand contact over 15% | 337 | 21.8 / 71.4 | 42.3 / 94.7 | 14% / 28% | 1% / 6% | 0.094 / 0.261 |
| ALL clips: frames the selection keeps | 2763 | 13.6 / 47.7 | 29.1 / 74.0 | 21% / 38% | 3% / 10% | 0.096 / 0.187 |
| ALL clips: frames the selection rejects | 1081 | 21.1 / 76.1 | 42.9 / 108.7 | 15% / 29% | 1% / 7% | 0.080 / 0.235 |

Of the 2763 kept frames, 37 are of an item that is in fact moving (truth); of the 1081 rejected, 498 are.

### dexycb: before / after

Clip-items with an estimate: 325 of 390 (83%); the rest say "not enough good frames". Items covered: 20 of 20. Frames used per estimate: median 10.

| group | n | dim err median / P90 mm | worst dim median / P90 mm | dims within 5 / 10 mm | all 3 within 5 / 10 mm |
|---|---|---|---|---|---|
| before: one frame (the clip's first), every clip-item | 390 | 13.2 / 49.3 | 28.9 / 74.4 | 20% / 40% | 3% / 14% |
| before: every single frame | 3844 | 15.0 / 55.9 | 32.1 / 89.4 | 19% / 36% | 3% / 9% |
| before: the clip's first frame, clip-items that get an estimate | 325 | 12.7 / 45.4 | 26.9 / 65.4 | 21% / 40% | 3% / 14% |
| median over all the clip's frames (no selection) | 389 | 13.1 / 45.5 | 28.1 / 71.5 | 22% / 40% | 3% / 12% |
| median over all frames, clip-items that get an estimate | 325 | 12.7 / 42.2 | 26.9 / 63.3 | 23% / 41% | 3% / 12% |
| AFTER: clip estimate (selection + median) | 325 | 12.7 / 43.5 | 26.8 / 64.1 | 22% / 40% | 4% / 10% |
| AFTER, held-out half of the clips | 170 | 13.2 / 44.2 | 26.8 / 64.6 | 21% / 38% | 4% / 8% |
| AFTER, tuning half | 155 | 12.2 / 42.3 | 26.2 / 63.3 | 23% / 41% | 5% / 11% |
| AFTER, truth round | 66 | 8.6 / 24.5 | 14.7 / 36.3 | 30% / 54% | 11% / 24% |
| AFTER, truth boxy | 112 | 11.0 / 31.1 | 20.8 / 42.5 | 28% / 46% | 5% / 12% |
| AFTER, truth irregular | 147 | 17.6 / 57.4 | 42.2 / 86.5 | 14% / 29% | 0% / 1% |
| same clip estimate on truth depth (upper bound) | 325 | 5.0 / 25.0 | 9.9 / 48.7 | 50% / 73% | 21% / 50% |
| truth depth, clip-items that get a MoGe estimate | 325 | 5.0 / 25.0 | 9.9 / 48.7 | 50% / 73% | 21% / 50% |
| AFTER, per item (median of its clips' estimates) | 20 | 7.7 / 31.1 | 15.8 / 40.8 | 33% / 58% | 5% / 25% |
| before, per item (median of all its single frames) | 20 | 6.2 / 31.5 | 13.9 / 41.2 | 47% / 68% | 15% / 40% |

Reported spread (largest of the three, robust SD across frames): median 5.9 mm, P90 19.4 mm. Worst-dimension error where the spread is below its median: 21.8 mm; above: 29.4 mm. Share of clip-items whose worst error is within 2 x the spread: 26% (the spread is frame-to-frame agreement; a scale error common to all frames is not in it).
Class agrees with the truth mesh's class: clip estimate 60% (n 325); single frames 53% (n 3844).

### dexycb: scale anchors (MoGe depth / truth depth under the item's mask, after each anchor)


**no anchor** (frames where the anchor exists: 3844 of 3844)

| frames | n | scale median (1 = right) | P10 / P90 | off by: median / P90 | within 5 % / 10 % |
|---|---|---|---|---|---|
| all: no anchor, same frames | 3844 | 0.972 | 0.837 / 1.157 | 0.092 / 0.197 | 28% / 54% |
| all: with the anchor | 3844 | 0.972 | 0.837 / 1.157 | 0.092 / 0.197 | 28% / 54% |
| near (< 0.45 m): no anchor, same frames | 0 | | | | |
| near (< 0.45 m): with the anchor | 0 | | | | |
| handled (moving or hand on it): no anchor, same frames | 703 | 1.009 | 0.864 / 1.215 | 0.084 / 0.239 | 30% / 56% |
| handled (moving or hand on it): with the anchor | 703 | 1.009 | 0.864 / 1.215 | 0.084 / 0.239 | 30% / 56% |
| still and hand-free (truth): no anchor, same frames | 3141 | 0.963 | 0.833 / 1.143 | 0.093 / 0.191 | 27% / 54% |
| still and hand-free (truth): with the anchor | 3141 | 0.963 | 0.833 / 1.143 | 0.093 / 0.191 | 27% / 54% |
| frames the selection keeps: no anchor, same frames | 2763 | 0.955 | 0.832 / 1.132 | 0.096 / 0.187 | 26% / 52% |
| frames the selection keeps: with the anchor | 2763 | 0.955 | 0.832 / 1.132 | 0.096 / 0.187 | 26% / 52% |

**support-plane height (true camera height above the table known)** (frames where the anchor exists: 2790 of 3844)

| frames | n | scale median (1 = right) | P10 / P90 | off by: median / P90 | within 5 % / 10 % |
|---|---|---|---|---|---|
| all: no anchor, same frames | 2790 | 0.948 | 0.833 / 1.132 | 0.095 / 0.190 | 26% / 53% |
| all: with the anchor | 2790 | 0.997 | 0.934 / 1.059 | 0.023 / 0.143 | 75% / 85% |
| near (< 0.45 m): no anchor, same frames | 0 | | | | |
| near (< 0.45 m): with the anchor | 0 | | | | |
| handled (moving or hand on it): no anchor, same frames | 414 | 1.027 | 0.879 / 1.267 | 0.092 / 0.267 | 28% / 53% |
| handled (moving or hand on it): with the anchor | 414 | 1.042 | 0.973 / 1.237 | 0.054 / 0.237 | 48% / 65% |
| still and hand-free (truth): no anchor, same frames | 2376 | 0.938 | 0.829 / 1.108 | 0.095 / 0.182 | 26% / 53% |
| still and hand-free (truth): with the anchor | 2376 | 0.994 | 0.914 / 1.034 | 0.021 / 0.112 | 80% / 89% |
| frames the selection keeps: no anchor, same frames | 2059 | 0.928 | 0.828 / 1.101 | 0.099 / 0.182 | 24% / 50% |
| frames the selection keeps: with the anchor | 2059 | 0.992 | 0.896 / 1.030 | 0.021 / 0.117 | 80% / 88% |

**support-plane height, one scale per clip (the library's anchor: median over good resting frames)** (frames where the anchor exists: 2716 of 3844)

| frames | n | scale median (1 = right) | P10 / P90 | off by: median / P90 | within 5 % / 10 % |
|---|---|---|---|---|---|
| all: no anchor, same frames | 2716 | 0.943 | 0.828 / 1.129 | 0.098 / 0.192 | 26% / 51% |
| all: with the anchor | 2716 | 0.993 | 0.847 / 1.093 | 0.038 / 0.195 | 58% / 76% |
| near (< 0.45 m): no anchor, same frames | 0 | | | | |
| near (< 0.45 m): with the anchor | 0 | | | | |
| handled (moving or hand on it): no anchor, same frames | 514 | 1.007 | 0.866 / 1.212 | 0.080 / 0.233 | 33% / 57% |
| handled (moving or hand on it): with the anchor | 514 | 1.067 | 0.897 / 1.215 | 0.100 / 0.250 | 30% / 50% |
| still and hand-free (truth): no anchor, same frames | 2202 | 0.929 | 0.825 / 1.108 | 0.100 / 0.187 | 24% / 50% |
| still and hand-free (truth): with the anchor | 2202 | 0.988 | 0.844 / 1.043 | 0.032 / 0.161 | 64% / 82% |
| frames the selection keeps: no anchor, same frames | 2154 | 0.929 | 0.825 / 1.109 | 0.101 / 0.187 | 24% / 49% |
| frames the selection keeps: with the anchor | 2154 | 0.988 | 0.843 / 1.046 | 0.032 / 0.165 | 64% / 81% |

**known item, ideal (the still other items' true depth scale in the same frame)** (frames where the anchor exists: 3816 of 3844)

| frames | n | scale median (1 = right) | P10 / P90 | off by: median / P90 | within 5 % / 10 % |
|---|---|---|---|---|---|
| all: no anchor, same frames | 3816 | 0.971 | 0.836 / 1.156 | 0.091 / 0.197 | 28% / 54% |
| all: with the anchor | 3816 | 1.002 | 0.950 / 1.090 | 0.023 / 0.128 | 75% / 87% |
| near (< 0.45 m): no anchor, same frames | 0 | | | | |
| near (< 0.45 m): with the anchor | 0 | | | | |
| handled (moving or hand on it): no anchor, same frames | 699 | 1.008 | 0.864 / 1.211 | 0.084 / 0.234 | 30% / 57% |
| handled (moving or hand on it): with the anchor | 699 | 1.029 | 0.892 / 1.228 | 0.090 / 0.242 | 39% / 54% |
| still and hand-free (truth): no anchor, same frames | 3117 | 0.963 | 0.833 / 1.142 | 0.093 / 0.191 | 27% / 54% |
| still and hand-free (truth): with the anchor | 3117 | 1.000 | 0.958 / 1.049 | 0.020 / 0.071 | 82% / 95% |
| frames the selection keeps: no anchor, same frames | 2735 | 0.954 | 0.831 / 1.131 | 0.096 / 0.187 | 26% / 52% |
| frames the selection keeps: with the anchor | 2735 | 0.999 | 0.956 / 1.045 | 0.019 / 0.070 | 83% / 95% |

**known item, realistic (other items' clip estimates vs their known sizes; median over them)** (frames where the anchor exists: 3764 of 3844)

| frames | n | scale median (1 = right) | P10 / P90 | off by: median / P90 | within 5 % / 10 % |
|---|---|---|---|---|---|
| all: no anchor, same frames | 3764 | 0.969 | 0.836 / 1.155 | 0.092 / 0.196 | 28% / 54% |
| all: with the anchor | 3764 | 1.024 | 0.907 / 1.198 | 0.063 / 0.225 | 42% / 67% |
| near (< 0.45 m): no anchor, same frames | 0 | | | | |
| near (< 0.45 m): with the anchor | 0 | | | | |
| handled (moving or hand on it): no anchor, same frames | 684 | 1.007 | 0.862 / 1.198 | 0.082 / 0.220 | 31% / 57% |
| handled (moving or hand on it): with the anchor | 684 | 1.061 | 0.899 / 1.244 | 0.098 / 0.265 | 28% / 51% |
| still and hand-free (truth): no anchor, same frames | 3080 | 0.961 | 0.832 / 1.142 | 0.094 / 0.192 | 27% / 53% |
| still and hand-free (truth): with the anchor | 3080 | 1.018 | 0.909 / 1.178 | 0.058 / 0.202 | 45% / 70% |
| frames the selection keeps: no anchor, same frames | 2710 | 0.952 | 0.831 / 1.131 | 0.096 / 0.187 | 26% / 52% |
| frames the selection keeps: with the anchor | 2710 | 1.019 | 0.908 / 1.179 | 0.058 / 0.206 | 45% / 70% |

**hand as a ruler, true palm lengths, labelled 2-D keypoints (>= 2 palm pairs seen)** (frames where the anchor exists: 1717 of 3844)

| frames | n | scale median (1 = right) | P10 / P90 | off by: median / P90 | within 5 % / 10 % |
|---|---|---|---|---|---|
| all: no anchor, same frames | 1717 | 0.957 | 0.836 / 1.159 | 0.095 / 0.196 | 26% / 53% |
| all: with the anchor | 1717 | 1.012 | 0.753 / 1.541 | 0.165 / 0.553 | 19% / 36% |
| near (< 0.45 m): no anchor, same frames | 0 | | | | |
| near (< 0.45 m): with the anchor | 0 | | | | |
| handled (moving or hand on it): no anchor, same frames | 407 | 1.020 | 0.872 / 1.244 | 0.096 / 0.247 | 26% / 52% |
| handled (moving or hand on it): with the anchor | 407 | 1.018 | 0.812 / 1.454 | 0.125 / 0.458 | 28% / 44% |
| still and hand-free (truth): no anchor, same frames | 1310 | 0.944 | 0.831 / 1.129 | 0.095 / 0.187 | 26% / 53% |
| still and hand-free (truth): with the anchor | 1310 | 1.009 | 0.735 / 1.545 | 0.176 / 0.576 | 17% / 33% |
| frames the selection keeps: no anchor, same frames | 1095 | 0.937 | 0.829 / 1.125 | 0.098 / 0.183 | 24% / 51% |
| frames the selection keeps: with the anchor | 1095 | 1.017 | 0.730 / 1.565 | 0.198 / 0.591 | 15% / 29% |

Hand within 15 cm of the item (407 frames):

| frames | n | scale median (1 = right) | P10 / P90 | off by: median / P90 | within 5 % / 10 % |
|---|---|---|---|---|---|
| no anchor | 407 | 1.026 | 0.875 / 1.247 | 0.096 / 0.250 | 26% / 52% |
| with the hand anchor | 407 | 1.035 | 0.869 / 1.519 | 0.113 / 0.519 | 30% / 47% |
| hand's own depth scale / item's depth scale (is the hand at the item's scale?) | 407 | 0.995 | 0.930 / 1.043 | 0.026 / 0.079 | 77% / 93% |

**Clip estimate with each anchor applied** (clip-items where both exist)

| group | n | dim err median / P90 mm | worst dim median / P90 mm | dims within 5 / 10 mm | all 3 within 5 / 10 mm |
|---|---|---|---|---|---|
| plane height (per clip): without | 254 | 12.4 / 40.9 | 26.0 / 61.6 | 23% / 41% | 4% / 10% |
| plane height (per clip): with | 254 | 8.2 / 33.5 | 16.6 / 61.3 | 35% / 58% | 7% / 27% |
| known item, realistic: without | 317 | 12.7 / 43.8 | 26.4 / 64.8 | 22% / 40% | 4% / 10% |
| known item, realistic: with | 317 | 10.9 / 42.5 | 22.9 / 67.6 | 25% / 47% | 3% / 16% |
| camera poses: without | 0 | | | | |
| camera poses: with | 0 | | | | |
| perfect scale (the item's own true depth scale; the bound for any anchor): without | 325 | 12.7 / 43.5 | 26.8 / 64.1 | 22% / 40% | 4% / 10% |
| perfect scale (the item's own true depth scale; the bound for any anchor): with | 325 | 7.6 / 35.3 | 17.2 / 65.2 | 38% / 58% | 11% / 27% |
| frames with the hand visible (item usually in the hand), median over them: without | 234 | 13.0 / 43.0 | 26.8 / 64.1 | 23% / 41% | 4% / 14% |
| frames with the hand visible, each scaled by its hand anchor: with | 234 | 19.7 / 67.7 | 38.2 / 99.2 | 18% / 32% | 3% / 11% |

### dexycb: shape (clip-items with an estimate, n 325)

| group | n | dim err median / P90 mm | worst dim median / P90 mm | dims within 5 / 10 mm | all 3 within 5 / 10 mm | class agrees |
|---|---|---|---|---|---|---|
| frames' majority class picks the completion | 325 | 12.7 / 43.8 | 26.8 / 65.3 | 22% / 40% | 4% / 9% | 60% |
| clip's median residuals, single-frame rule | 325 | 12.9 / 44.3 | 27.1 / 68.5 | 22% / 39% | 4% / 9% | 59% |
| cylinder completion only if over 80% of frames say round (the library's rule) | 325 | 12.7 / 43.5 | 26.8 / 64.1 | 22% / 40% | 4% / 10% | |
| always the box completion | 325 | 12.8 / 43.8 | 28.1 / 65.2 | 22% / 40% | 4% / 9% | |
| always the cylinder completion | 325 | 18.1 / 68.6 | 41.9 / 107.2 | 18% / 30% | 3% / 7% | |
| the better of the two per clip-item (bound: a perfect class call) | 325 | 12.1 / 40.2 | 22.9 / 58.4 | 24% / 42% | 5% / 12% | |
| truth round: majority class | 66 | 8.7 / 24.4 | 14.5 / 35.1 | 30% / 54% | 11% / 24% |
| truth round: always box | 66 | 9.9 / 34.7 | 19.8 / 42.4 | 31% / 50% | 8% / 20% |
| truth boxy: majority class | 112 | 10.8 / 31.1 | 20.8 / 42.0 | 28% / 47% | 5% / 12% |
| truth boxy: always box | 112 | 10.8 / 31.0 | 20.8 / 42.5 | 28% / 47% | 5% / 12% |
| truth irregular: majority class | 147 | 17.6 / 58.3 | 42.9 / 89.6 | 14% / 28% | 0% / 1% |
| truth irregular: always box | 147 | 17.4 / 56.6 | 40.5 / 84.3 | 15% / 29% | 1% / 3% |

| primitive kept for the clip-item | n | Chamfer median / P90 mm |
|---|---|---|
| majority class primitive | 325 | 7.9 / 17.5 |
| always the box | 325 | 8.2 / 15.5 |
| always the cylinder | 325 | 11.9 / 30.5 |
| lower residual of the two | 325 | 8.5 / 21.3 |
| better of the two (bound) | 325 | 7.3 / 13.6 |

## hot3d: 2764 frame-items, 346 clip-items, 63 clips, 33 items

### hot3d: single frames, by what the frame selection measures (tuning half: 32 clips)

| group | n | dim err median / P90 mm | worst dim median / P90 mm | dims within 5 / 10 mm | all 3 within 5 / 10 mm | depth scale off by: median / P90 |
|---|---|---|---|---|---|---|
| all frames with a fit (tuning half) | 1455 | 14.3 / 62.1 | 30.8 / 104.6 | 21% / 39% | 2% / 11% | 0.123 / 0.364 |
| hand contact 0%-0% | 780 | 11.0 / 39.2 | 22.9 / 70.4 | 26% / 47% | 3% / 15% | 0.105 / 0.241 |
| hand contact 0%-5% | 44 | 12.1 / 39.9 | 26.1 / 116.1 | 27% / 43% | 5% / 9% | 0.071 / 0.178 |
| hand contact 5%-15% | 94 | 11.5 / 54.3 | 26.2 / 88.4 | 27% / 45% | 5% / 17% | 0.108 / 0.255 |
| hand contact 15%-40% | 244 | 17.2 / 70.1 | 38.0 / 115.6 | 18% / 34% | 1% / 7% | 0.147 / 0.420 |
| hand contact 40%-100% | 293 | 27.8 / 106.5 | 58.2 / 161.6 | 10% / 21% | 0% / 2% | 0.226 / 0.779 |
| cut off by the image edge | 213 | 19.6 / 83.9 | 45.1 / 138.5 | 16% / 33% | 0% / 5% | 0.114 / 0.331 |
| whole in the image | 1242 | 14.0 / 59.7 | 28.4 / 95.8 | 22% / 40% | 2% / 12% | 0.125 / 0.379 |
| resting on a seen plane | 482 | 10.1 / 41.7 | 21.9 / 67.9 | 29% / 50% | 3% / 17% | 0.095 / 0.231 |
| not resting | 973 | 17.1 / 73.2 | 34.6 / 119.1 | 17% / 34% | 1% / 9% | 0.143 / 0.472 |
| truth: moving | 236 | 34.3 / 116.4 | 64.4 / 174.4 | 10% / 19% | 0% / 2% | 0.336 / 0.926 |
| truth: still | 1219 | 12.6 / 47.9 | 27.0 / 84.8 | 23% / 43% | 2% / 13% | 0.105 / 0.254 |
| hand-free, whole, angular size 0-0.008 sr | 186 | 9.8 / 35.0 | 23.2 / 51.4 | 32% / 51% | 5% / 18% | 0.120 / 0.247 |
| hand-free, whole, angular size 0.008-0.03 sr | 461 | 9.4 / 31.2 | 19.4 / 48.6 | 28% / 53% | 3% / 19% | 0.102 / 0.221 |
| hand-free, whole, angular size 0.03-0.06 sr | 52 | 12.4 / 55.8 | 26.3 / 83.4 | 22% / 42% | 4% / 10% | 0.119 / 0.216 |
| hand-free, whole, angular size 0.06-9 sr | 55 | 17.2 / 42.9 | 30.9 / 58.8 | 15% / 28% | 4% / 7% | 0.063 / 0.182 |
| hand contact at or under 15% (the rule) | 918 | 11.2 / 41.1 | 23.3 / 75.4 | 26% / 47% | 3% / 15% | 0.103 / 0.244 |
| hand contact over 15% | 537 | 22.7 / 90.4 | 47.1 / 146.6 | 14% / 27% | 1% / 4% | 0.176 / 0.676 |
| ALL clips: frames the selection keeps | 1349 | 10.6 / 36.4 | 21.1 / 56.9 | 27% / 48% | 3% / 17% | 0.088 / 0.217 |
| ALL clips: frames the selection rejects | 1413 | 21.6 / 87.8 | 46.6 / 138.9 | 15% / 29% | 1% / 5% | 0.145 / 0.615 |

Of the 1349 kept frames, 31 are of an item that is in fact moving (truth); of the 1413 rejected, 445 are.

### hot3d: before / after

Clip-items with an estimate: 195 of 346 (56%); the rest say "not enough good frames". Items covered: 33 of 33. Frames used per estimate: median 6.

| group | n | dim err median / P90 mm | worst dim median / P90 mm | dims within 5 / 10 mm | all 3 within 5 / 10 mm |
|---|---|---|---|---|---|
| before: one frame (the clip's first), every clip-item | 345 | 15.1 / 68.3 | 31.9 / 120.1 | 21% / 39% | 2% / 12% |
| before: every single frame | 2762 | 14.8 / 64.2 | 30.9 / 106.7 | 21% / 38% | 2% / 11% |
| before: the clip's first frame, clip-items that get an estimate | 195 | 12.6 / 49.5 | 27.1 / 77.7 | 24% / 42% | 2% / 14% |
| median over all the clip's frames (no selection) | 327 | 12.3 / 48.4 | 23.0 / 80.7 | 23% / 43% | 2% / 13% |
| median over all frames, clip-items that get an estimate | 195 | 10.1 / 32.0 | 20.0 / 50.5 | 28% / 49% | 3% / 17% |
| AFTER: clip estimate (selection + median) | 195 | 9.4 / 30.9 | 20.1 / 47.1 | 31% / 52% | 3% / 20% |
| AFTER, held-out half of the clips | 86 | 9.7 / 34.6 | 20.0 / 48.1 | 28% / 52% | 2% / 21% |
| AFTER, tuning half | 109 | 9.0 / 29.4 | 20.2 / 45.2 | 33% / 53% | 3% / 19% |
| AFTER, truth round | 34 | 6.9 / 22.7 | 16.7 / 28.7 | 39% / 65% | 6% / 29% |
| AFTER, truth boxy | 55 | 10.3 / 29.8 | 18.0 / 43.1 | 27% / 48% | 0% / 16% |
| AFTER, truth irregular | 106 | 9.9 / 35.5 | 21.5 / 55.2 | 31% / 50% | 3% / 19% |
| same clip estimate on truth depth (upper bound) | 195 | 5.7 / 23.0 | 11.4 / 38.8 | 46% / 70% | 13% / 40% |
| truth depth, clip-items that get a MoGe estimate | 195 | 5.7 / 23.0 | 11.4 / 38.8 | 46% / 70% | 13% / 40% |
| AFTER, per item (median of its clips' estimates) | 33 | 6.3 / 21.3 | 15.9 / 31.8 | 41% / 65% | 12% / 33% |
| before, per item (median of all its single frames) | 33 | 7.9 / 23.0 | 14.0 / 29.7 | 40% / 61% | 9% / 30% |

Reported spread (largest of the three, robust SD across frames): median 9.1 mm, P90 31.2 mm. Worst-dimension error where the spread is below its median: 15.7 mm; above: 24.4 mm. Share of clip-items whose worst error is within 2 x the spread: 51% (the spread is frame-to-frame agreement; a scale error common to all frames is not in it).
Class agrees with the truth mesh's class: clip estimate 57% (n 195); single frames 52% (n 2762).

### hot3d: scale anchors (MoGe depth / truth depth under the item's mask, after each anchor)


**no anchor** (frames where the anchor exists: 2762 of 2762)

| frames | n | scale median (1 = right) | P10 / P90 | off by: median / P90 | within 5 % / 10 % |
|---|---|---|---|---|---|
| all: no anchor, same frames | 2762 | 1.104 | 0.969 / 1.382 | 0.113 / 0.382 | 26% / 46% |
| all: with the anchor | 2762 | 1.104 | 0.969 / 1.382 | 0.113 / 0.382 | 26% / 46% |
| near (< 0.45 m): no anchor, same frames | 527 | 1.296 | 1.033 / 2.058 | 0.296 / 1.058 | 13% / 24% |
| near (< 0.45 m): with the anchor | 527 | 1.296 | 1.033 / 2.058 | 0.296 / 1.058 | 13% / 24% |
| handled (moving or hand on it): no anchor, same frames | 1065 | 1.158 | 0.999 / 1.695 | 0.162 / 0.695 | 20% / 34% |
| handled (moving or hand on it): with the anchor | 1065 | 1.158 | 0.999 / 1.695 | 0.162 / 0.695 | 20% / 34% |
| still and hand-free (truth): no anchor, same frames | 1697 | 1.077 | 0.952 / 1.228 | 0.091 / 0.231 | 30% / 53% |
| still and hand-free (truth): with the anchor | 1697 | 1.077 | 0.952 / 1.228 | 0.091 / 0.231 | 30% / 53% |
| frames the selection keeps: no anchor, same frames | 1349 | 1.078 | 0.969 / 1.216 | 0.088 / 0.217 | 29% / 54% |
| frames the selection keeps: with the anchor | 1349 | 1.078 | 0.969 / 1.216 | 0.088 / 0.217 | 29% / 54% |

**support-plane height (true camera height above the table known)** (frames where the anchor exists: 444 of 2762)

| frames | n | scale median (1 = right) | P10 / P90 | off by: median / P90 | within 5 % / 10 % |
|---|---|---|---|---|---|
| all: no anchor, same frames | 444 | 1.081 | 0.999 / 1.209 | 0.081 / 0.209 | 32% / 61% |
| all: with the anchor | 444 | 0.989 | 0.912 / 1.042 | 0.027 / 0.135 | 73% / 87% |
| near (< 0.45 m): no anchor, same frames | 73 | 1.081 | 0.990 / 1.266 | 0.081 / 0.266 | 37% / 56% |
| near (< 0.45 m): with the anchor | 73 | 0.989 | 0.944 / 1.069 | 0.027 / 0.084 | 75% / 93% |
| handled (moving or hand on it): no anchor, same frames | 92 | 1.109 | 1.004 / 1.273 | 0.109 / 0.273 | 30% / 46% |
| handled (moving or hand on it): with the anchor | 92 | 1.017 | 0.956 / 1.146 | 0.034 / 0.279 | 66% / 78% |
| still and hand-free (truth): no anchor, same frames | 352 | 1.078 | 0.997 / 1.189 | 0.079 / 0.189 | 32% / 65% |
| still and hand-free (truth): with the anchor | 352 | 0.985 | 0.904 / 1.027 | 0.026 / 0.101 | 75% / 90% |
| frames the selection keeps: no anchor, same frames | 315 | 1.080 | 1.004 / 1.186 | 0.080 / 0.186 | 30% / 65% |
| frames the selection keeps: with the anchor | 315 | 0.985 | 0.880 / 1.029 | 0.027 / 0.120 | 75% / 89% |

**support-plane height, one scale per clip (the library's anchor: median over good resting frames)** (frames where the anchor exists: 481 of 2762)

| frames | n | scale median (1 = right) | P10 / P90 | off by: median / P90 | within 5 % / 10 % |
|---|---|---|---|---|---|
| all: no anchor, same frames | 481 | 1.088 | 0.999 / 1.246 | 0.088 / 0.246 | 32% / 56% |
| all: with the anchor | 481 | 0.994 | 0.916 / 1.126 | 0.043 / 0.144 | 57% / 81% |
| near (< 0.45 m): no anchor, same frames | 83 | 1.112 | 0.994 / 1.973 | 0.112 / 0.973 | 35% / 43% |
| near (< 0.45 m): with the anchor | 83 | 0.994 | 0.915 / 1.929 | 0.070 / 0.929 | 33% / 59% |
| handled (moving or hand on it): no anchor, same frames | 124 | 1.124 | 1.005 / 1.868 | 0.124 / 0.868 | 29% / 37% |
| handled (moving or hand on it): with the anchor | 124 | 1.042 | 0.942 / 1.856 | 0.063 / 0.856 | 44% / 62% |
| still and hand-free (truth): no anchor, same frames | 357 | 1.081 | 0.998 / 1.199 | 0.081 / 0.199 | 33% / 62% |
| still and hand-free (truth): with the anchor | 357 | 0.983 | 0.910 / 1.058 | 0.040 / 0.106 | 62% / 87% |
| frames the selection keeps: no anchor, same frames | 334 | 1.084 | 1.000 / 1.197 | 0.084 / 0.197 | 30% / 62% |
| frames the selection keeps: with the anchor | 334 | 0.987 | 0.925 / 1.055 | 0.034 / 0.096 | 68% / 91% |

**known item, ideal (the still other items' true depth scale in the same frame)** (frames where the anchor exists: 2701 of 2762)

| frames | n | scale median (1 = right) | P10 / P90 | off by: median / P90 | within 5 % / 10 % |
|---|---|---|---|---|---|
| all: no anchor, same frames | 2701 | 1.101 | 0.969 / 1.358 | 0.110 / 0.359 | 27% / 46% |
| all: with the anchor | 2701 | 1.005 | 0.949 / 1.225 | 0.029 / 0.245 | 65% / 79% |
| near (< 0.45 m): no anchor, same frames | 501 | 1.271 | 1.031 / 2.032 | 0.271 / 1.032 | 14% / 25% |
| near (< 0.45 m): with the anchor | 501 | 1.119 | 0.988 / 1.869 | 0.143 / 0.869 | 36% / 45% |
| handled (moving or hand on it): no anchor, same frames | 1025 | 1.149 | 0.997 / 1.678 | 0.154 / 0.678 | 21% / 35% |
| handled (moving or hand on it): with the anchor | 1025 | 1.032 | 0.954 / 1.590 | 0.059 / 0.590 | 47% / 61% |
| still and hand-free (truth): no anchor, same frames | 1676 | 1.077 | 0.952 / 1.226 | 0.090 / 0.229 | 30% / 53% |
| still and hand-free (truth): with the anchor | 1676 | 0.998 | 0.948 / 1.059 | 0.022 / 0.103 | 77% / 90% |
| frames the selection keeps: no anchor, same frames | 1344 | 1.078 | 0.968 / 1.215 | 0.088 / 0.217 | 29% / 54% |
| frames the selection keeps: with the anchor | 1344 | 1.000 | 0.950 / 1.059 | 0.021 / 0.094 | 78% / 91% |

**known item, realistic (other items' clip estimates vs their known sizes; median over them)** (frames where the anchor exists: 2649 of 2762)

| frames | n | scale median (1 = right) | P10 / P90 | off by: median / P90 | within 5 % / 10 % |
|---|---|---|---|---|---|
| all: no anchor, same frames | 2649 | 1.101 | 0.968 / 1.357 | 0.110 / 0.357 | 27% / 46% |
| all: with the anchor | 2649 | 1.063 | 0.950 / 1.354 | 0.080 / 0.354 | 35% / 59% |
| near (< 0.45 m): no anchor, same frames | 494 | 1.256 | 1.031 / 1.849 | 0.255 / 0.849 | 14% / 25% |
| near (< 0.45 m): with the anchor | 494 | 1.204 | 0.950 / 1.879 | 0.204 / 0.879 | 19% / 32% |
| handled (moving or hand on it): no anchor, same frames | 1004 | 1.148 | 0.997 / 1.634 | 0.155 / 0.634 | 21% / 35% |
| handled (moving or hand on it): with the anchor | 1004 | 1.119 | 0.972 / 1.693 | 0.132 / 0.693 | 22% / 42% |
| still and hand-free (truth): no anchor, same frames | 1645 | 1.077 | 0.952 / 1.227 | 0.089 / 0.230 | 30% / 53% |
| still and hand-free (truth): with the anchor | 1645 | 1.041 | 0.935 / 1.164 | 0.063 / 0.170 | 42% / 70% |
| frames the selection keeps: no anchor, same frames | 1311 | 1.078 | 0.968 / 1.216 | 0.088 / 0.217 | 29% / 54% |
| frames the selection keeps: with the anchor | 1311 | 1.047 | 0.959 / 1.156 | 0.059 / 0.164 | 44% / 72% |

**camera poses (device poses known; kept frames, camera moved >= 3 cm)** (frames where the anchor exists: 1533 of 2762)

| frames | n | scale median (1 = right) | P10 / P90 | off by: median / P90 | within 5 % / 10 % |
|---|---|---|---|---|---|
| all: no anchor, same frames | 1533 | 1.080 | 0.951 / 1.241 | 0.094 / 0.243 | 29% / 52% |
| all: with the anchor | 1533 | 0.859 | 0.533 / 1.080 | 0.167 / 0.486 | 16% / 32% |
| near (< 0.45 m): no anchor, same frames | 113 | 1.210 | 1.034 / 1.576 | 0.210 / 0.576 | 9% / 22% |
| near (< 0.45 m): with the anchor | 113 | 0.913 | 0.611 / 1.270 | 0.209 / 0.439 | 19% / 32% |
| handled (moving or hand on it): no anchor, same frames | 306 | 1.114 | 0.969 / 1.405 | 0.117 / 0.404 | 23% / 41% |
| handled (moving or hand on it): with the anchor | 306 | 0.860 | 0.457 / 1.192 | 0.196 / 0.579 | 12% / 28% |
| still and hand-free (truth): no anchor, same frames | 1227 | 1.075 | 0.942 / 1.215 | 0.087 / 0.218 | 30% / 55% |
| still and hand-free (truth): with the anchor | 1227 | 0.859 | 0.557 / 1.061 | 0.161 / 0.458 | 17% / 33% |
| frames the selection keeps: no anchor, same frames | 1150 | 1.075 | 0.962 / 1.211 | 0.085 / 0.213 | 31% / 57% |
| frames the selection keeps: with the anchor | 1150 | 0.859 | 0.528 / 1.053 | 0.160 / 0.488 | 17% / 34% |

Camera movement within the frames used: median 12 cm, P10 4 cm, P90 25 cm (177 clip-items; 7 include a frame where the item in fact moved).
| camera moved 3-10 cm: with the anchor, kept frames | 446 | 0.761 | 0.426 / 0.993 | 0.239 / 0.574 | 10% / 20% |
| camera moved 10-20 cm: with the anchor, kept frames | 436 | 0.851 | 0.587 / 1.008 | 0.152 / 0.413 | 18% / 35% |
| camera moved 20-900 cm: with the anchor, kept frames | 268 | 0.968 | 0.818 / 1.184 | 0.088 / 0.238 | 27% / 57% |

**Clip estimate with each anchor applied** (clip-items where both exist)

| group | n | dim err median / P90 mm | worst dim median / P90 mm | dims within 5 / 10 mm | all 3 within 5 / 10 mm |
|---|---|---|---|---|---|
| plane height (per clip): without | 43 | 8.3 / 21.1 | 15.7 / 29.9 | 36% / 58% | 2% / 30% |
| plane height (per clip): with | 43 | 5.7 / 22.1 | 14.0 / 31.7 | 41% / 69% | 5% / 28% |
| known item, realistic: without | 189 | 9.4 / 30.8 | 20.2 / 46.5 | 31% / 52% | 3% / 21% |
| known item, realistic: with | 189 | 8.9 / 29.5 | 17.4 / 44.3 | 32% / 55% | 6% / 20% |
| camera poses: without | 177 | 8.9 / 30.7 | 20.1 / 47.7 | 33% / 53% | 3% / 21% |
| camera poses: with | 177 | 18.9 / 65.8 | 36.7 / 94.7 | 15% / 31% | 0% / 6% |
| perfect scale (the item's own true depth scale; the bound for any anchor): without | 195 | 9.4 / 30.9 | 20.1 / 47.1 | 31% / 52% | 3% / 20% |
| perfect scale (the item's own true depth scale; the bound for any anchor): with | 195 | 7.0 / 27.3 | 16.1 / 46.1 | 39% / 60% | 7% / 25% |

### hot3d: shape (clip-items with an estimate, n 195)

| group | n | dim err median / P90 mm | worst dim median / P90 mm | dims within 5 / 10 mm | all 3 within 5 / 10 mm | class agrees |
|---|---|---|---|---|---|---|
| frames' majority class picks the completion | 195 | 10.1 / 32.0 | 20.4 / 47.8 | 31% / 50% | 3% / 17% | 57% |
| clip's median residuals, single-frame rule | 195 | 10.0 / 30.8 | 20.4 / 47.1 | 31% / 50% | 3% / 18% | 53% |
| cylinder completion only if over 80% of frames say round (the library's rule) | 195 | 9.4 / 30.9 | 20.1 / 47.1 | 31% / 52% | 3% / 20% | |
| always the box completion | 195 | 9.4 / 30.9 | 20.1 / 47.1 | 30% / 52% | 3% / 20% | |
| always the cylinder completion | 195 | 15.0 / 49.0 | 28.0 / 82.9 | 22% / 36% | 2% / 9% | |
| the better of the two per clip-item (bound: a perfect class call) | 195 | 9.3 / 28.9 | 18.0 / 42.4 | 31% / 53% | 4% / 23% | |
| truth round: majority class | 34 | 7.8 / 21.6 | 16.7 / 29.7 | 37% / 62% | 6% / 26% |
| truth round: always box | 34 | 7.4 / 22.7 | 16.7 / 28.7 | 39% / 65% | 9% / 29% |
| truth boxy: majority class | 55 | 11.0 / 33.2 | 19.5 / 46.2 | 27% / 48% | 0% / 15% |
| truth boxy: always box | 55 | 10.3 / 29.8 | 17.3 / 43.1 | 25% / 49% | 0% / 18% |
| truth irregular: majority class | 106 | 10.7 / 35.9 | 22.0 / 54.9 | 31% / 47% | 3% / 16% |
| truth irregular: always box | 106 | 10.3 / 35.5 | 22.0 / 55.2 | 30% / 49% | 2% / 18% |

| primitive kept for the clip-item | n | Chamfer median / P90 mm |
|---|---|---|
| majority class primitive | 195 | 8.9 / 20.2 |
| always the box | 195 | 10.1 / 20.4 |
| always the cylinder | 195 | 9.4 / 28.4 |
| lower residual of the two | 195 | 7.7 / 19.8 |
| better of the two (bound) | 195 | 6.8 / 15.7 |
