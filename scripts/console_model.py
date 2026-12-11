"""Bake the G2 robot model for the console's 3D view (run on the Mac, once per URDF change).

    .venv/bin/python scripts/console_model.py            # data/twin/g2/mj*/g2.urdf -> console/static/g2_model-<hash>.{json,bin}

The twin's URDF and the official meshes (the vendor's, converted to .obj by roplay.sim.g2_model),
meshes over MIN_FACES decimated to about RATIO of their faces (never below MIN_FACES) (left and right arms share one copy), vertices quantised
to 16 bits over each mesh's box, plus the joint tree with origins, axes, limits and <mimic>.
The browser does the FK and the drawing; the robot only serves these two files once (the browser
keeps them: the name carries a content hash). A .gz copy is written next to each for the tunnel.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import struct
import sys
import xml.etree.ElementTree as ET

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "roplay", "runtime", "g2", "console", "static")


def _twin_urdf() -> str:
    """The twin build's URDF (data/twin/g2/mj<version>/, one per MuJoCo version; the URDF is the same
    in each): the newest build, or the old single-folder layout."""
    import glob

    builds = sorted(glob.glob(os.path.join(ROOT, "data", "twin", "g2", "mj*", "g2.urdf")), key=os.path.getmtime)
    return builds[-1] if builds else os.path.join(ROOT, "data", "twin", "g2", "g2.urdf")
RATIO = 0.18
MIN_FACES = 6000  # the body's own meshes are already coarse (<6k faces): decimating them tore the base
CREASE = 0.5  # rad: vertices are split at sharper edges, so flat CAD faces shade flat in the browser
# The real robot is white with dark joints and grippers; the .obj colours are mostly missing.
COLORS = [("gripper", "#3f3f46"), ("camera", "#27272a"), ("wheel", "#27272a"), ("head_link3", "#e4e4e7"),
          ("arm_", "#f4f4f5"), ("body_link", "#e4e4e7"), ("base_link", "#d4d4d8"), ("", "#d4d4d8")]


def floats(s, n=3, default=0.0):
    return [float(x) for x in s.split()] if s else [default] * n


def color_for(link: str) -> str:
    return next(c for k, c in COLORS if k in link)


def decimate(v: np.ndarray, f: np.ndarray, target: int):
    if len(f) <= target:
        return v, f
    import fast_simplification

    v2, f2 = fast_simplification.simplify(v.astype(np.float32), f.astype(np.int32), target_reduction=1 - target / len(f))
    return v2, f2


def bake(urdf: str, ratio: float = RATIO):
    import trimesh

    base = os.path.dirname(urdf)
    r = ET.parse(urdf).getroot()
    meshes, mesh_index, blobs, offset = [], {}, [], 0
    links = []
    for l in r.findall("link"):
        vis = []
        for v in l.findall("visual"):
            m = v.find("geometry/mesh")
            if m is None:
                continue
            fn = m.get("filename")
            if fn not in mesh_index:
                tm = trimesh.load(os.path.join(base, fn), force="mesh")
                verts, faces = decimate(np.asarray(tm.vertices), np.asarray(tm.faces), max(MIN_FACES, int(len(tm.faces) * ratio)))
                tm2 = trimesh.Trimesh(np.asarray(verts, np.float64), np.asarray(faces), process=True)
                tm2 = trimesh.graph.smooth_shade(tm2, angle=CREASE)
                verts, faces = np.asarray(tm2.vertices, np.float64), np.asarray(tm2.faces)
                if m.get("scale"):
                    verts = verts * np.array(floats(m.get("scale")))
                lo, hi = verts.min(0), verts.max(0)
                span = np.maximum(hi - lo, 1e-9)
                qv = np.round((verts - lo) / span * 65535).astype("<u2")
                idx = np.asarray(faces, "<u2" if len(verts) < 65536 else "<u4")
                entry = {"file": fn, "nv": len(verts), "nf": len(faces), "lo": lo.round(6).tolist(),
                         "span": span.round(6).tolist(), "idx32": idx.dtype.itemsize == 4}
                pos_b, idx_b = qv.tobytes(), idx.tobytes()
                entry["pos"] = [offset, len(pos_b)]
                offset += len(pos_b)
                pad = (-offset) % 4
                blobs += [pos_b, b"\0" * pad]
                offset += pad
                entry["idx"] = [offset, len(idx_b)]
                offset += len(idx_b)
                pad = (-offset) % 4
                blobs += [idx_b, b"\0" * pad]
                offset += pad
                mesh_index[fn] = len(meshes)
                meshes.append(entry)
            o = v.find("origin")
            vis.append({"mesh": mesh_index[fn], "xyz": floats(o.get("xyz") if o is not None else None),
                        "rpy": floats(o.get("rpy") if o is not None else None)})
        links.append({"name": l.get("name"), "color": color_for(l.get("name")), "visuals": vis})
    joints = []
    for j in r.findall("joint"):
        o, ax, mim, lim = j.find("origin"), j.find("axis"), j.find("mimic"), j.find("limit")
        jj = {"name": j.get("name"), "type": j.get("type"), "parent": j.find("parent").get("link"),
              "child": j.find("child").get("link"),
              "xyz": floats(o.get("xyz") if o is not None else None), "rpy": floats(o.get("rpy") if o is not None else None),
              "axis": floats(ax.get("xyz") if ax is not None else None, default=0.0) if ax is not None else [1.0, 0.0, 0.0]}
        if lim is not None and lim.get("lower") is not None:
            jj["limit"] = [float(lim.get("lower")), float(lim.get("upper"))]
        if mim is not None:
            jj["mimic"] = {"joint": mim.get("joint"), "mult": float(mim.get("multiplier", 1)), "off": float(mim.get("offset", 0))}
        joints.append(jj)
    return {"robot": r.get("name"), "links": links, "joints": joints, "meshes": meshes}, b"".join(blobs)


def sensors(path: str) -> dict:
    """The LiDAR mounts (pose of each sensor in base_link: t, q xyzw), for the Navigation view."""
    try:
        ex = json.load(open(path))
    except (OSError, ValueError):
        return {}
    out = {}
    for k, key in (("lidar_f", "kChassisFrontLidarToBaseLink"), ("lidar_b", "kChassisBackLidarToBaseLink")):
        if key in ex:
            out[k] = {"t": [round(x, 6) for x in ex[key]["t"]], "q": [round(x, 8) for x in ex[key]["q_xyzw"]]}
    return out


def footprint(urdf: str) -> list:
    """The chassis outline in base_link: [xmin, xmax, ymin, ymax] of base_link's mesh (m)."""
    import trimesh

    r = ET.parse(urdf).getroot()
    l = next(x for x in r.findall("link") if x.get("name") == "base_link")
    v = l.find("visual")
    tm = trimesh.load(os.path.join(os.path.dirname(urdf), v.find("geometry/mesh").get("filename")), force="mesh")
    o = v.find("origin")
    xyz = floats(o.get("xyz") if o is not None else None)
    lo, hi = tm.vertices.min(0)[:2] + xyz[:2], tm.vertices.max(0)[:2] + xyz[:2]  # rpy of base_link's visual is 0
    return [round(float(lo[0]), 3), round(float(hi[0]), 3), round(float(lo[1]), 3), round(float(hi[1]), 3)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--urdf", default=_twin_urdf())
    ap.add_argument("--ratio", type=float, default=RATIO)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--extrinsics", default=os.path.join(ROOT, "data", "robot", "g2_2026-11-28", "sensor_extrinsics.json"),
                    help="this unit's factory sensor mounts (twin_snapshot.py): the LiDARs' poses in base_link")
    a = ap.parse_args(argv)
    if not os.path.exists(a.urdf):
        sys.exit(f"{a.urdf} missing: build the twin first (python -m roplay.sim.g2_model)")
    model, blob = bake(a.urdf, a.ratio)
    model["sensors"] = sensors(a.extrinsics)
    model["footprint"] = footprint(a.urdf)
    h = hashlib.sha1(blob + json.dumps(model, sort_keys=True).encode()).hexdigest()[:10]
    model["bin"] = f"g2_model-{h}.bin"
    model["source"] = os.path.relpath(a.urdf, ROOT)
    os.makedirs(a.out, exist_ok=True)
    for f in os.listdir(a.out):  # one model at a time
        if f.startswith("g2_model-"):
            os.remove(os.path.join(a.out, f))
    js = json.dumps(model, separators=(",", ":")).encode()
    for name, data in ((f"g2_model-{h}.json", js), (model["bin"], blob)):
        with open(os.path.join(a.out, name), "wb") as f:
            f.write(data)
        with gzip.open(os.path.join(a.out, name + ".gz"), "wb", 9) as f:
            f.write(data)
    nf = sum(m["nf"] for m in model["meshes"])
    print(f"g2_model-{h}: {len(model['links'])} links, {len(model['joints'])} joints, {len(model['meshes'])} meshes, "
          f"{nf} faces, bin {len(blob) / 1e6:.2f} MB (gz {os.path.getsize(os.path.join(a.out, model['bin'] + '.gz')) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
