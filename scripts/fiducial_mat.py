"""Print the capture session's mat (roplay/perception/fiducial_mat.py): 4 A4 landscape sheets A-D.

    .venv/bin/python scripts/fiducial_mat.py out/fiducials/mat_a4.pdf
Print at 100 % (actual size, no fit-to-page) and check the 100 mm bar with a ruler.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout's roplay, not the venv's install

from roplay.perception.fiducial_mat import render_pdf

out = Path(sys.argv[1] if len(sys.argv) > 1 else "out/fiducials/mat_a4.pdf")
out.parent.mkdir(parents=True, exist_ok=True)
print(render_pdf(str(out)))
