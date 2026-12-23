"""Vid2Sim (Track B): human video -> SkillPackage 1.2 draft -> twin-checked skill.

contract.py   what a video draft must fill (V1), checked by `check_draft`
extract.py    hand + object tracks (any source: a dataset's ground truth or our perception) -> draft
twin.py       rehearse a draft in the twin with a library of our choosing
docs/research/vid2sim.md has the contract, the pipeline and the numbers.
"""
