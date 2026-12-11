"""Builds the 2026-11-28 offline-analysis figures: annotated head photos (PNG, base64) and SVG charts
(theme colours via CSS classes). Run the three analysis scripts first.

    .venv/bin/python scripts/analysis/report_1128.py <out_dir>   -> <out_dir>/figs.json
"""

import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from roplay.embodiment import load_profile
from roplay.perception.camera import CameraGeometry, project

ROOT = Path(__file__).resolve().parents[2]
PROPS = ROOT / "data" / "robot" / "props_1128"
SNAP = ROOT / "data" / "robot" / "g2_2026-11-28"
P = load_profile("agibot_g2_omnipicker")
geo = CameraGeometry(P)
STATIC = [(0.82, -0.60), (0.96, -0.42), (1.00, 0.555), (0.81, 0.635), (0.88, 0.57)]  # other table items


def is_static(c):
    return min(np.hypot(c[0] - a, c[1] - b) for a, b in STATIC) < 0.04


def cans():
    A = json.load(open(PROPS / "analysis.json"))
    rows, photos = [], {}
    for r in A:
        meta = json.load(open(PROPS / f"{r['label']}.json"))
        T = geo.pose("head_color", meta["joints"])
        cam = P.cameras["head_color"]
        im = Image.open(PROPS / f"{r['label']}_head_color.jpg").convert("RGB")
        dr = ImageDraw.Draw(im)
        floor = -0.040822
        ztab = r["table_height"] + floor
        found = [c for c in r["cans"] if not is_static(c["centre"])]
        for c in found:
            cx, cy = c["centre"]
            lying = c["height"] < 0.09
            h = c["height"]
            # box corners of the measured cylinder (diameter 66 mm) projected into the color camera
            rad = 0.033 if not lying else c["width"] / 2
            pts = np.array([[cx + dx, cy + dy, ztab + dz] for dx in (-0.033, 0.033) for dy in (-rad, rad)
                            for dz in (0, h)])
            uv, _ = project(pts, T, tuple(cam.intrinsics), cam.distortion)
            x0, y0 = uv.min(0)
            x1, y1 = uv.max(0)
            px = np.array(im)[int(y0):int(y1) + 1, int(x0):int(x1) + 1].reshape(-1, 3).astype(float)
            red = np.mean((px[:, 0] > 60) & (px[:, 0] > 1.35 * px[:, 1]))
            kind = "Coke (red)" if red > 0.08 else "gold"
            c.update(kind=kind, box=[float(x0), float(y0), float(x1), float(y1)], lying=bool(lying))
            dr.rectangle([x0, y0, x1, y1], outline=(255, 214, 0), width=2)
            lab = f"{h*1000:.0f} mm" if not lying else f"lying {h*1000:.0f} mm"
            k = found.index(c)
            ly = y0 - 14 if k % 2 == 0 else y1 + 1
            dr.rectangle([x0, ly, x0 + 6 * len(lab) + 6, ly + 14], fill=(255, 214, 0))
            dr.text((x0 + 3, ly + 1), lab, fill=(0, 0, 0), font=ImageFont.load_default())
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=82)
        photos[r["label"]] = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        gaps = [float(np.hypot(*np.subtract(a["centre"], b["centre"]))) for a, b in zip(found, found[1:])]
        rows.append(dict(label=r["label"], note=r["note"], table=r["table_height"], tilt=r["table_tilt_deg"],
                         rms=r["table_rms_mm"], cans=found, gaps=gaps))
    return rows, photos


# ---- SVG helpers -------------------------------------------------------------------------------
def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def lidar_svg():
    a = json.load(open(SNAP / "lidar_self_analysis.json"))
    z = np.load(SNAP / "lidar_self_analysis.npz")
    bz = a["base_z"]
    W, H, pad = 560, 420, 40
    views = []
    for view, (xi, yi, xr, yr, xl, yl) in {
        "top": (1, 0, (1.6, -1.6), (-1.0, 2.0), "y (m, left +)", "x (m, forward)"),
        "side": (0, 2, (-1.0, 2.0), (0.0, 1.6), "x (m, forward)", "height above floor (m)"),
    }.items():
        def sx(v):
            return pad + (v - xr[0]) / (xr[1] - xr[0]) * (W - 2 * pad)

        def sy(v):
            return H - pad - (v - yr[0]) / (yr[1] - yr[0]) * (H - 2 * pad)

        out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="LiDAR {view} view" class="chart">']
        for t in np.arange(np.ceil(min(xr) * 2) / 2, max(xr) + 1e-6, 0.5):
            out.append(f'<line class="grid" x1="{sx(t):.1f}" x2="{sx(t):.1f}" y1="{pad}" y2="{H-pad}"/>'
                       f'<text class="tick" x="{sx(t):.1f}" y="{H-pad+14}" text-anchor="middle">{t:g}</text>')
        for t in np.arange(np.ceil(yr[0] * 2) / 2, yr[1] + 1e-6, 0.5):
            out.append(f'<line class="grid" x1="{pad}" x2="{W-pad}" y1="{sy(t):.1f}" y2="{sy(t):.1f}"/>'
                       f'<text class="tick" x="{pad-6}" y="{sy(t)+4:.1f}" text-anchor="end">{t:g}</text>')
        out.append(f'<text class="axis" x="{W/2}" y="{H-6}" text-anchor="middle">{xl}</text>'
                   f'<text class="axis" transform="translate(11 {H/2}) rotate(-90)" text-anchor="middle">{yl}</text>')
        if view == "side":
            b0, b1 = a["band"]
            out.append(f'<rect class="band" x="{pad}" width="{W-2*pad}" y="{sy(b1):.1f}" height="{sy(b0)-sy(b1):.1f}"/>'
                       f'<text class="note" x="{W-pad-4}" y="{sy(b1)+13:.1f}" text-anchor="end">obstacle band '
                       f'{b0*100:.0f}–{b1*100:.0f} cm</text>')
        bx, by = a["self_box"]
        if view == "top":
            out.append(f'<rect class="box" x="{sx(by):.1f}" y="{sy(bx):.1f}" width="{sx(-by)-sx(by):.1f}" '
                       f'height="{sy(-bx)-sy(bx):.1f}"/><text class="note" x="{sx(-by)+4:.1f}" y="{sy(-bx)-4:.1f}">'
                       f'current self box</text>')
        else:
            out.append(f'<line class="boxl" x1="{sx(-bx):.1f}" x2="{sx(-bx):.1f}" y1="{pad}" y2="{H-pad}"/>'
                       f'<line class="boxl" x1="{sx(bx):.1f}" x2="{sx(bx):.1f}" y1="{pad}" y2="{H-pad}"/>')
        for key in ("front", "back"):
            p, s = z[f"{key}_pts"], z[f"{key}_self"]
            pp = p.copy()
            pp[:, 2] += bz
            sel = (pp[:, xi] - min(xr) > 0) & (pp[:, xi] < max(xr)) & (pp[:, yi] > yr[0]) & (pp[:, yi] < yr[1])
            for cls, m in (("w", sel & ~s), ("s", sel & s)):
                q = pp[m][:: (2 if cls == "w" else 1)]
                out.append("".join(f'<circle class="{cls}" cx="{sx(v[xi]):.1f}" cy="{sy(v[yi]):.1f}" r="1.6"/>'
                                   for v in q))
        if view == "top":  # robot marker
            out.append(f'<path class="robot" d="M{sx(0):.1f} {sy(0.18):.1f} L{sx(0.1):.1f} {sy(-0.08):.1f} '
                       f'L{sx(-0.1):.1f} {sy(-0.08):.1f} Z"/>')
        out.append("</svg>")
        views.append("".join(out))
    return views, a


def base_svg():
    runs = [("10 cm back", -10, -15.2, "ok", "back10_c"), ("10 cm fwd", 10, 14.6, "ok", "fwd10_c"),
            ("10 cm back", -10, -9.1, "ok", "back10_2"), ("10 cm fwd", 10, 15.6, "stopped", "fwd10_2"),
            ("1 cm back", -1, 0.0, "ignored", "back1cm")]
    W, H, pad, row = 560, 40 + 34 * len(runs), 110, 34

    def sx(v):
        return pad + (v + 18) / 36 * (W - pad - 20)

    out = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="Base moves: commanded vs measured">']
    for t in range(-15, 16, 5):
        out.append(f'<line class="grid" x1="{sx(t):.1f}" x2="{sx(t):.1f}" y1="10" y2="{H-26}"/>'
                   f'<text class="tick" x="{sx(t):.1f}" y="{H-12}" text-anchor="middle">{t:+d}</text>')
    out.append(f'<line class="zero" x1="{sx(0):.1f}" x2="{sx(0):.1f}" y1="10" y2="{H-26}"/>')
    for i, (lab, c, m, st, f) in enumerate(runs):
        y = 26 + i * row
        out.append(f'<text class="lab" x="{pad-10}" y="{y+4}" text-anchor="end">{lab}</text>'
                   f'<line class="delta" x1="{sx(c):.1f}" x2="{sx(m):.1f}" y1="{y}" y2="{y}"/>'
                   f'<circle class="cmd" cx="{sx(c):.1f}" cy="{y}" r="5"><title>{f}: commanded {c:+} cm</title></circle>'
                   f'<circle class="meas" cx="{sx(m):.1f}" cy="{y}" r="5"><title>{f}: odometry {m:+.1f} cm ({st})'
                   f'</title></circle><text class="val" x="{sx(m) + (10 if m >= c else -10):.1f}" y="{y+4}" '
                   f'text-anchor="{"start" if m >= c else "end"}">{m - c:+.1f} cm</text>')
    out.append("</svg>")
    return "".join(out)


def arm_svg(side="right"):
    a = json.load(open(SNAP / "arm_resp_analysis.json"))
    fit = json.load(open(SNAP / "arm_damping_fit.json"))[side]
    names = [n for n in a if f"_{side[0]}_" in n]
    W, row, pad = 560, 30, 70
    H = 50 + row * len(names)

    def sx(v):
        return pad + v / 140 * (W - pad - 60)

    out = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="{side} arm lag, real vs twin">']
    for t in range(0, 141, 20):
        out.append(f'<line class="grid" x1="{sx(t):.1f}" x2="{sx(t):.1f}" y1="8" y2="{H-30}"/>'
                   f'<text class="tick" x="{sx(t):.1f}" y="{H-16}" text-anchor="middle">{t}</text>')
    out.append(f'<text class="axis" x="{(W+pad)/2}" y="{H-2}" text-anchor="middle">lag behind command, ms '
               f'(0.5 Hz sine)</text>')
    for i, n in enumerate(names):
        y = 22 + i * row
        r, t, f = a[n]["real"]["lag_ms_2s"], a[n]["twin"]["lag_ms_2s"], fit[n]["lag2_fit"]
        out.append(f'<text class="lab" x="{pad-10}" y="{y+4}" text-anchor="end">J{n[-1]}</text>'
                   f'<line class="delta" x1="{sx(r):.1f}" x2="{sx(t):.1f}" y1="{y}" y2="{y}"/>'
                   f'<circle class="twin" cx="{sx(t):.1f}" cy="{y}" r="5"><title>J{n[-1]} twin now: {t:.0f} ms'
                   f'</title></circle>'
                   f'<rect class="fit" x="{sx(f)-4:.1f}" y="{y-4}" width="8" height="8" transform="rotate(45 {sx(f):.1f} {y})">'
                   f'<title>J{n[-1]} twin with fitted damping: {f:.0f} ms</title></rect>'
                   f'<circle class="real" cx="{sx(r):.1f}" cy="{y}" r="5"><title>J{n[-1]} real: {r:.0f} ms</title></circle>'
                   f'<text class="val" x="{W-6}" y="{y+4}" text-anchor="end">{t - r:+.0f} ms</text>')
    out.append("</svg>")
    return "".join(out)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    rows, photos = cans()
    lidar, la = lidar_svg()
    json.dump(dict(cans=rows, photos=photos, lidar=lidar, lidar_stats=la, base=base_svg(),
                   arm_r=arm_svg("right"), arm_l=arm_svg("left"),
                   arm=json.load(open(SNAP / "arm_resp_analysis.json")),
                   fit=json.load(open(SNAP / "arm_damping_fit.json"))), open(out / "figs.json", "w"))
    for r in rows:
        print(r["label"], f"table {r['table']*100:.1f}", [(c["kind"], round(c["height"]*1e3), round(c["width"]*1e3))
                                                        for c in r["cans"]], [round(g*100, 1) for g in r["gaps"]])
