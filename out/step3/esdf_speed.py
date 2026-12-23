import time

import numpy as np
from scipy import ndimage

from roplay.sim.curobo_plan import unseen_esdf_np

z = np.load("out/curobo/cube_1205__right/keepout.npz")
U = z["unseen"].astype(bool)
print("grid", U.shape, U.sum())
t = time.perf_counter()
a = unseen_esdf_np(U, 0.02, 0.02, dims_cells=[260, 260, 158])
print("exact", round(time.perf_counter() - t, 2))
Uu = U.repeat(2, 0).repeat(2, 1).repeat(2, 2)
P = np.zeros([260, 260, 158], bool)
n = [min(x, y) for x, y in zip(Uu.shape, P.shape)]
P[:n[0], :n[1], :n[2]] = Uu[:n[0], :n[1], :n[2]]
t = time.perf_counter()
o = ndimage.distance_transform_edt(~P)
print("outside edt", round(time.perf_counter() - t, 2))
t = time.perf_counter()
i = ndimage.distance_transform_cdt(P, "chessboard")
print("inside cdt", round(time.perf_counter() - t, 2))
t = time.perf_counter()
i2 = ndimage.distance_transform_edt(P)
print("inside edt", round(time.perf_counter() - t, 2))
# outside only where it matters: the EDT of the 2 cm grid, upsampled (a lower bound? compare)
t = time.perf_counter()
o2 = ndimage.distance_transform_edt(~U) * 0.02 - 0.01
print("2cm edt", round(time.perf_counter() - t, 3))
