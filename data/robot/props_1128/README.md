# Prop shots, 2026-11-28 (robot standing still at the lab table)

Taken with `roplay/runtime/g2/capture_view.py`. Per shot `can_NN`: head color (640x400 jpg),
head depth (640x400 uint16 mm, `.npy`, its own camera, see the profile's `head_depth` mount),
both wrist colors (1280x1056), and `can_NN.json` (joint positions at capture + a note).

Only cans were on hand (a red Coke can and a gold can, 66 mm x 122 mm standard 355 ml):
- 01 both cans near the grippers, ~14 cm apart; table top ~76-78 cm above the carpet
- 02 both further out (~1.3 m from the head camera), ~18 cm apart
- 03 Coke on its side
- 04 Coke half hidden behind the gold can
- 05 Coke next to the right gripper (good right-wrist close-up)
- 06 Coke alone, new spot

Hand measurements are rough (tape, by eye). Use the can's known size and the table plane as the
real checks; don't fit anything to the tape numbers.
