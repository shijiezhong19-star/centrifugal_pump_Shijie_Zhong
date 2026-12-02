# =====================================================================
#  Clear Edition  ·  Doctor Zhong Shijie 开发
# =====================================================================
from __future__ import annotations

import json
import math
import re
import struct
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator, UnivariateSpline, griddata
from scipy.ndimage import gaussian_filter, median_filter
from scipy.spatial import cKDTree
from PIL import Image, ImageChops

for fp in (
    "/System/Library/AssetsV2/com_apple_MobileAsset_Font8/86ba2c91f017a3749571a82f2c6d890ac7ffb2fb.asset/AssetData/PingFang.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
    "/System/Library/Fonts/STHeiti Light.ttc",
):
    if Path(fp).exists():
        try:
            font_manager.fontManager.addfont(fp)
        except Exception:
            pass
        name = font_manager.FontProperties(fname=fp).get_name()
        plt.rcParams["font.family"] = name
        plt.rcParams["axes.unicode_minus"] = False
        break

ROOT = Path(__file__).resolve().parents[1]  # clear/
OUT = Path(__file__).resolve().parent       # clear/figures/
CASE = ROOT / "out/cavitation_v1/openfoam"
GEOM = ROOT / "out/inputs/geometry.json"
IMP_GROUPS = ROOT / "out/impeller/groups"
VOL_STL = ROOT / "out/volute/volute_fluid.stl"
FIG_W_IN = 10.0 / 2.54
FIG_DPI = 200


def _latest_time(case: Path) -> str:
    times = []
    for p in case.iterdir():
        if p.is_dir() and p.name.replace(".", "", 1).isdigit():
            try:
                times.append((float(p.name), p.name))
            except ValueError:
                pass
    if not times:
        raise SystemExit(f"no time dirs in {case}")
    return max(times)[1]


TIME = "1000"


def slog(*a):
    print("[final-figs]", *a, flush=True)


def _is_ascii(raw: bytes) -> bool:
    head = raw[:4096]
    return b"format      ascii" in head or b"format     ascii" in head


def read_owner_ncells(pm: Path) -> int:
    txt = (pm / "owner").read_text(errors="ignore")
    m = re.search(r"nCells:\s*(\d+)", txt)
    if m:
        return int(m.group(1))
    raise SystemExit("cannot read nCells")


def read_vol_scalar(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    if not _is_ascii(raw):
        raise SystemExit(f"expect ascii {path}")
    s = raw.decode("latin1", errors="ignore")
    m = re.search(
        r"internalField\s+nonuniform\s+List<scalar>\s*\n?\s*(\d+)\s*\n?\(\n(.*?)\n\)\s*;",
        s,
        re.S,
    )
    if not m:
        raise SystemExit(f"parse scalar fail {path}")
    n = int(m.group(1))
    vals = np.fromstring(m.group(2), sep=" ", dtype=float)
    if vals.size != n:
        raise SystemExit(f"scalar size {vals.size}!={n}")
    return vals


def read_vol_vector(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    if not _is_ascii(raw):
        raise SystemExit(f"expect ascii {path}")
    s = raw.decode("latin1", errors="ignore")
    m = re.search(
        r"internalField\s+nonuniform\s+List<vector>\s*\n?\s*(\d+)\s*\n?\(\n(.*?)\n\)\s*;",
        s,
        re.S,
    )
    if not m:
        raise SystemExit(f"parse vector fail {path}")
    n = int(m.group(1))
    vals = np.fromstring(m.group(2).replace("(", " ").replace(")", " "), sep=" ", dtype=float)
    return vals.reshape(n, 3)


def midspan_curve(geometry_json: Path):
    g = json.loads(geometry_json.read_text())
    hub, shroud = g["hub"], g["shroud"]
    n = min(len(hub), len(shroud))
    rs, zs, ms = [], [], []
    macc = 0.0
    for i in range(n):
        zh, rh = hub[i][0] * 1e-3, hub[i][1] * 1e-3
        zs_, rs_ = shroud[i][0] * 1e-3, shroud[i][1] * 1e-3
        z = 0.5 * (zh + zs_)
        r = 0.5 * (rh + rs_)
        if i:
            macc += math.hypot(r - rs[-1], z - zs[-1])
        rs.append(r)
        zs.append(z)
        ms.append(macc)
    return np.asarray(rs), np.asarray(zs), np.asarray(ms), int(g.get("n_blades", 6) or 6)


def project_to_span(C, rs, zs, ms):
    x, y, z = C[:, 0], C[:, 1], C[:, 2]
    r = np.hypot(x, y)
    idx = np.clip(np.searchsorted(rs, r) - 1, 0, len(rs) - 2)
    r0, r1 = rs[idx], rs[idx + 1]
    z0, z1 = zs[idx], zs[idx + 1]
    m0, m1 = ms[idx], ms[idx + 1]
    den = np.where(np.abs(r1 - r0) < 1e-14, 1.0, r1 - r0)
    t = np.clip((r - r0) / den, 0.0, 1.0)
    z_mid = z0 + t * (z1 - z0)
    m = m0 + t * (m1 - m0)
    dist = np.abs(z - z_mid)
    theta = np.arctan2(y, x)
    return r, theta, m, dist, z_mid


def read_stl(path: Path):
    raw = path.read_bytes()
    if len(raw) >= 84 and not raw.lstrip().lower().startswith(b"solid"):
        ntri = struct.unpack_from("<I", raw, 80)[0]
        need = 84 + ntri * 50
        if need <= len(raw) + 200:
            tris = np.empty((ntri, 3, 3), dtype=np.float64)
            off = 84
            for i in range(ntri):
                vals = struct.unpack_from("<12fH", raw, off)
                tris[i, 0] = vals[3:6]
                tris[i, 1] = vals[6:9]
                tris[i, 2] = vals[9:12]
                off += 50
            v = tris
        else:
            v = None
    else:
        v = None
    if v is None:
        txt = raw.decode("latin1", errors="ignore")
        verts = []
        for line in txt.splitlines():
            line = line.strip()
            if line.lower().startswith("vertex"):
                verts.append([float(x) for x in line.split()[1:4]])
        if not verts:
            raise ValueError(f"empty stl {path}")
        v = np.asarray(verts, float).reshape(-1, 3, 3)
    scale = 1e-3 if np.nanmax(np.abs(v)) > 2.0 else 1.0
    if b"units=mm" in raw[:80].lower():
        scale = 1e-3
    return v * scale


def _midspan_curve_from_stl(path: Path, rs, zs, ms, ztol=0.0025):
    tris = read_stl(path)
    pts = tris.reshape(-1, 3)
    r = np.hypot(pts[:, 0], pts[:, 1])
    z = pts[:, 2]
    idx = np.clip(np.searchsorted(rs, r) - 1, 0, len(rs) - 2)
    den = np.where(np.abs(rs[idx + 1] - rs[idx]) < 1e-14, 1.0, rs[idx + 1] - rs[idx])
    t = np.clip((r - rs[idx]) / den, 0.0, 1.0)
    z_mid = zs[idx] + t * (zs[idx + 1] - zs[idx])
    m = ms[idx] + t * (ms[idx + 1] - ms[idx])
    dist = np.abs(z - z_mid)
    keep = dist < ztol
    if keep.sum() < 40:
        keep = dist < ztol * 2.0
    if keep.sum() < 20:
        return None
    mm = m[keep]
    th = np.arctan2(pts[keep, 1], pts[keep, 0])
    nb = 100
    edges = np.linspace(float(mm.min()), float(mm.max()), nb + 1)
    m_c, th_c = [], []
    for i in range(nb):
        sel = (mm >= edges[i]) & (mm < edges[i + 1] if i < nb - 1 else mm <= edges[i + 1])
        if sel.sum() < 2:
            continue
        m_c.append(0.5 * (edges[i] + edges[i + 1]))
        # circular mean in bin (avoids ±pi branch cut)
        ang = th[sel]
        th_c.append(float(np.arctan2(np.mean(np.sin(ang)), np.mean(np.cos(ang)))))
    if len(m_c) < 8:
        return None
    m_c = np.asarray(m_c, float)
    th_c = np.unwrap(np.asarray(th_c, float))
    try:
        spl = UnivariateSpline(m_c, th_c, k=3, s=2e-4 * len(m_c))
        mg = np.linspace(m_c.min(), m_c.max(), 240)
        return mg, spl(mg)
    except Exception:
        return m_c, th_c


def _wrap_to_half(x):
    """Map to (-0.5, 0.5]."""
    return x - np.round(x)


def _design_camber_b2b(rs, zs, ms, pitch: float):
    """Prefer design midspan camber/thickness (cleaner LE) over STL slice."""
    try:
        import sys
        sys.path.insert(0, str(ROOT / "program"))
        import pumpython as pp
        task = json.loads((ROOT / "out/inputs/task.json").read_text())
        geom = json.loads(GEOM.read_text())
        g = dict(geom)
        w = g["walls"]
        g["walls"] = {
            "t": np.asarray(w["t"], float),
            "hub": np.asarray(w["hub"], float),
            "shroud": np.asarray(w["shroud"], float),
        }
        case = pp.DesignCase(
            pp.throughflow_input(task, g),
            int(g["z_main"]), int(g["split"]),
            float(g["m_cut1"]), float(g["m_cut2"]),
            float(g["k_split"]), float(g.get("le_frac", 0) or 0),
        )
        P = pp.passage_build(case, None, verbose=False)
        imid = P.r.shape[0] // 2
        j0, j1 = P.j0, P.j1
        th_c = np.asarray(P.theta[imid, j0 : j1 + 1], float)
        r = np.asarray(P.r[imid, j0 : j1 + 1], float)
        t = np.asarray(P.thick[imid, j0 : j1 + 1], float)
        dth = 0.5 * t / np.maximum(r, 1e-9)
        mg = np.interp(r, rs, ms)
        pitch_p = float(P.dtheta) if getattr(P, "dtheta", None) else pitch
        return {
            "PS": (mg, (-dth) / pitch_p),
            "SS": (mg, (+dth) / pitch_p),
            "_th_c": (mg, th_c),
            "_pitch": pitch_p,
        }
    except Exception as exc:
        slog("design camber fallback", repr(exc))
        return None


def blade_outline_b2b(rs, zs, ms, pitch: float):
    """Camber from design (θc); metal PS/SS from midspan STL (matches CFD thickness)."""
    des = _design_camber_b2b(rs, zs, ms, pitch)
    raw = {}
    for name, fname in (("PS", "single_blade_ps.stl"), ("SS", "single_blade_ss.stl")):
        path_stl = IMP_GROUPS / fname
        if not path_stl.exists():
            continue
        try:
            cur = _midspan_curve_from_stl(path_stl, rs, zs, ms)
        except Exception as exc:
            slog("outline skip", fname, repr(exc))
            continue
        if cur is None:
            slog("outline empty", fname)
            continue
        raw[name] = cur
    if "PS" not in raw or "SS" not in raw:
        return des or {}
    m_ps, th_ps = raw["PS"]
    m_ss, th_ss = raw["SS"]
    m_lo = max(float(m_ps.min()), float(m_ss.min()))
    m_hi = min(float(m_ps.max()), float(m_ss.max()))
    mg = np.linspace(m_lo, m_hi, 240)
    th_ps_i = np.interp(mg, m_ps, th_ps)
    th_ss_i = np.interp(mg, m_ss, th_ss)
    d = th_ps_i - th_ss_i
    d = d - pitch * np.round(d / pitch)
    th_ps_i = th_ss_i + d
    # metal-centered camber from STL (keeps strip symmetric about y=0)
    th_c = 0.5 * (th_ps_i + th_ss_i)
    pitch_u = float(des["_pitch"]) if des is not None else pitch
    d_ps = th_ps_i - th_c
    d_ss = th_ss_i - th_c
    d_ps = d_ps - pitch_u * np.round(d_ps / pitch_u)
    d_ss = d_ss - pitch_u * np.round(d_ss / pitch_u)
    return {
        "PS": (mg, d_ps / pitch_u),
        "SS": (mg, d_ss / pitch_u),
        "_th_c": (mg, th_c),
        "_pitch": pitch_u,
    }


def _metal_mask_camber(TT, MM, outlines, pad=0.001):
    """Metal band between camber-relative PS/SS."""
    mg, ps = outlines["PS"]
    _, ss = outlines["SS"]
    ps_i = np.interp(MM, mg, ps, left=np.nan, right=np.nan)
    ss_i = np.interp(MM, mg, ss, left=np.nan, right=np.nan)
    lo = np.minimum(ps_i, ss_i)
    hi = np.maximum(ps_i, ss_i)
    return np.isfinite(lo) & np.isfinite(hi) & (TT >= lo - pad) & (TT <= hi + pad)


def plot_b2b_planar(m, th, val, path, title, cmap, clim=None, outlines=None, pitch=None,
                    median_size=9, smooth_sigma=3.2, m_lim="sample", empty_fill=None):
    """Blade-to-blade in (θ - θc)/pitch — blade metal is a near-horizontal strip.

    m_lim:
      - "sample": crop from sample percentiles (default)
      - "outline": full camber LE→TE window (same framing as midspan b2b)
      - (m_min, m_max): explicit metres
    empty_fill: if not None, paint non-metal gaps with this value (keeps midspan-like sheet).
    """
    if outlines is None or "_th_c" not in outlines:
        raise SystemExit("b2b needs camber outline (_th_c)")

    mask = np.isfinite(val) & np.isfinite(th) & np.isfinite(m)
    m, th, val = m[mask], th[mask], val[mask]

    pitch_u = float(outlines.get("_pitch", pitch))
    mg_c, th_c = outlines["_th_c"]
    th_c_i = np.interp(m, mg_c, th_c, left=th_c[0], right=th_c[-1])
    thn = _wrap_to_half((th - th_c_i) / pitch_u)

    # drop deep-metal samples only; keep near-wall fluid for interpolation
    metal = _metal_mask_camber(thn, m, outlines, pad=-0.001)
    if (~metal).sum() > 0.3 * metal.size:
        m, thn, val = m[~metal], thn[~metal], val[~metal]

    m_le, m_te = float(mg_c[0]), float(mg_c[-1])
    if m_lim == "outline":
        m_min, m_max = m_le - 0.022, m_te + 0.003
    elif m_lim == "sample":
        m_min = max(float(np.nanpercentile(m, 1)), m_le - 0.022)
        m_max = min(float(np.nanpercentile(m, 99)), m_te + 0.003)
    else:
        m_min, m_max = float(m_lim[0]), float(m_lim[1])
    keep = (m >= m_min) & (m <= m_max)
    # outline framing may extend past local samples; keep whatever falls inside
    if keep.any():
        m, thn, val = m[keep], thn[keep], val[keep]

    nm, nt = 320, 200
    mg = np.linspace(m_min, m_max, nm)
    tg = np.linspace(-0.5, 0.5, nt)
    MM, TT = np.meshgrid(mg, tg)
    # Avoid scipy.griddata (segfaults on folded multi-passage samples); bin + kNN only.
    scale = m_max - m_min + 1e-12
    pts = np.column_stack([m / scale, thn])
    # unique-ish subsample for kNN stability
    if pts.shape[0] > 40000:
        rng = np.random.default_rng(0)
        sel = rng.choice(pts.shape[0], 40000, replace=False)
        pts_s, val_s = pts[sel], val[sel]
    else:
        pts_s, val_s = pts, val
    tree = cKDTree(pts_s)
    qq = np.column_stack([(MM / scale).ravel(), TT.ravel()])
    d, ix = tree.query(qq, k=1)
    d = d.reshape(MM.shape)
    nn_d = tree.query(pts_s, k=min(8, len(pts_s)))[0]
    soft = float(np.clip(np.median(nn_d[:, 1]) * 5.0, 0.03, 0.09))
    inside = d <= soft
    Znear = val_s[ix].reshape(MM.shape)
    mi = np.clip(np.searchsorted(mg, m) - 1, 0, nm - 1)
    ti = np.clip(np.searchsorted(tg, thn) - 1, 0, nt - 1)
    acc = np.zeros((nt, nm), float)
    cnt = np.zeros((nt, nm), float)
    np.add.at(acc, (ti, mi), val)
    np.add.at(cnt, (ti, mi), 1.0)
    Zbin = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
    Z = np.where(np.isfinite(Zbin), Zbin, Znear)
    fill = np.where(inside, Z, np.nanmedian(Z[inside]) if inside.any() else 0.0)
    if median_size and median_size > 1:
        fill = median_filter(fill, size=int(median_size))
    sm = gaussian_filter(fill, sigma=float(smooth_sigma)) if smooth_sigma and smooth_sigma > 0 else fill
    metal_g = _metal_mask_camber(TT, MM, outlines, pad=0.001)
    Z = np.where(inside & (~metal_g), sm, np.nan)
    if empty_fill is not None:
        # Full-passage sheet: unsampled fluid → empty_fill; metal stays blank.
        Z = np.where(metal_g, np.nan, np.where(np.isfinite(Z), Z, float(empty_fill)))

    if clim is None:
        lo, hi = np.nanpercentile(Z[np.isfinite(Z)], [2, 98])
    else:
        lo, hi = clim
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = 0.0, 1.0

    fig_w_in = 15.0 / 2.54
    fig, ax = plt.subplots(figsize=(fig_w_in, fig_w_in * 0.85 / 1.55), dpi=FIG_DPI)
    plt.rcParams.update({"font.size": 9})
    cmap_obj = plt.get_cmap(cmap).copy()
    cmap_obj.set_bad("white")
    cf = ax.pcolormesh(
        MM * 1e3, TT, np.ma.masked_invalid(Z),
        shading="auto", cmap=cmap_obj, vmin=lo, vmax=hi, rasterized=True,
    )
    mo_ps, th_ps = outlines["PS"]
    mo_ss, th_ss = outlines["SS"]
    ax.fill_between(mo_ps * 1e3, th_ps, np.interp(mo_ps, mo_ss, th_ss),
                     color="white", linewidth=0, zorder=3)
    ax.plot(mo_ps * 1e3, th_ps, color="k", lw=1.7, label="PS", zorder=4)
    ax.plot(mo_ss * 1e3, th_ss, color="k", lw=1.3, label="SS", zorder=4)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.set_xlim(m_min * 1e3, m_max * 1e3)
    ax.set_ylim(-0.5, 0.5)
    ax.set_xlabel(r"$m$ [mm]", fontsize=9)
    ax.set_ylabel(r"$(\theta-\theta_c)/\mathrm{pitch}$ [-]", fontsize=9)
    ax.tick_params(labelsize=9)
    cb = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.02)
    cb.ax.tick_params(labelsize=9)
    # Round LE/TE in figure space: a data-space circle is a needle because
    # m is in mm and pitch is dimensionless.
    fig.tight_layout()
    fig.canvas.draw()
    pos = ax.get_position()
    fw, fh = fig.get_size_inches()
    aw = max(pos.width * fw, 1e-6)
    ah = max(pos.height * fh, 1e-6)
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    mm_per_in = (xmax - xmin) / aw
    pitch_per_in = (ymax - ymin) / ah

    def _round_end(m_mm, y_a, y_b, upstream):
        y_lo, y_hi = (y_a, y_b) if y_a <= y_b else (y_b, y_a)
        yc = 0.5 * (y_lo + y_hi)
        ry = 0.5 * (y_hi - y_lo)
        if ry < 1e-8:
            return 0.0
        rx = ry * mm_per_in / pitch_per_in
        phi = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 48)
        sign = -1.0 if upstream else 1.0
        xm = m_mm + sign * rx * np.cos(phi)
        ym = yc + ry * np.sin(phi)
        ax.fill(np.r_[m_mm, xm, m_mm], np.r_[y_lo, ym, y_hi],
                color="white", linewidth=0, zorder=5)
        ax.plot(xm, ym, color="k", lw=1.7, zorder=6)
        return rx

    rx_le = _round_end(float(mo_ps[0] * 1e3), float(th_ps[0]), float(np.interp(mo_ps[0], mo_ss, th_ss)), True)
    rx_te = _round_end(float(mo_ps[-1] * 1e3), float(th_ps[-1]), float(np.interp(mo_ps[-1], mo_ss, th_ss)), False)
    ax.set_xlim(m_min * 1e3 - rx_le * 1.15, m_max * 1e3 + rx_te * 1.15)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    slog("b2b", path.name, "clim", lo, hi)



def _trim_white(path: Path, pad: int = 6) -> None:
    """Crop the uniform white border; keep the PNG dpi so LaTeX sizes it correctly."""
    im = Image.open(path)
    im.load()
    dpi = im.info.get("dpi", (200, 200))
    box = ImageChops.difference(
        im.convert("RGB"), Image.new("RGB", im.size, "white")
    ).getbbox()
    if box is not None:
        box = (
            max(0, box[0] - pad), max(0, box[1] - pad),
            min(im.width, box[2] + pad), min(im.height, box[3] + pad),
        )
        im.crop(box).save(path, dpi=dpi)


def plot_stl_3d(stls, path, elev=22, azim=-55, max_tris=60000):
    """Solid surfaces only: z flipped, no axes / grid / labels."""
    fig = plt.figure(figsize=(FIG_W_IN, FIG_W_IN * 0.92), dpi=FIG_DPI)
    ax = fig.add_subplot(111, projection="3d")
    pts = []
    for stl, col, alpha in stls:
        if stl is None or not Path(stl).exists():
            continue
        tris = read_stl(Path(stl))
        n = tris.shape[0]
        step = max(1, n // max(1000, int(max_tris)))
        tris = tris[::step]
        # invert z
        ax.plot_trisurf(
            tris[:, :, 0].ravel(),
            tris[:, :, 1].ravel(),
            (-tris[:, :, 2]).ravel(),
            triangles=np.arange(tris.shape[0] * 3).reshape(-1, 3),
            color=col,
            alpha=alpha,
            linewidth=0.0,
            edgecolor=col,
            shade=True,
        )
        pts.append(tris.reshape(-1, 3))
    if not pts:
        plt.close(fig)
        slog("3d-geom skip empty", path.name)
        return
    ax.set_axis_off()
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")
    try:
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        ax.xaxis.pane.set_edgecolor("none")
        ax.yaxis.pane.set_edgecolor("none")
        ax.zaxis.pane.set_edgecolor("none")
        ax.grid(False)
    except Exception:
        pass
    ax.view_init(elev=elev, azim=azim)
    P = np.concatenate(pts, axis=0)
    c = P.mean(axis=0)
    r = 0.55 * np.max(np.ptp(P, axis=0))
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    # plotted as -z
    ax.set_zlim(-(c[2] + r), -(c[2] - r))
    fig.savefig(path, bbox_inches="tight", facecolor="white", pad_inches=0.02)
    _trim_white(path)
    plt.close(fig)
    slog("3d-geom", path.name)


def _impeller_surface_stls():
    """Wall surfaces ending at R2 — exclude outlet-extension patches (hub/shroud d,e, outlet)."""
    g = IMP_GROUPS
    blades = [
        (g / "wheel_blade_ps.stl", "#1F4E79", 1.0),
        (g / "wheel_blade_ss.stl", "#2E75B6", 1.0),
        (g / "wheel_blade_le.stl", "#5B9BD5", 1.0),
        (g / "wheel_blade_te.stl", "#5B9BD5", 1.0),
    ]
    # a,b,c = inlet + blade channel; d,e = radial outlet extension into volute space
    hubs = [(g / f"wheel_hub_{s}.stl", "#7F8C8D", 1.0) for s in "abc"]
    shrouds = [(g / f"wheel_shroud_{s}.stl", "#B0B7BD", 0.85) for s in "abc"]
    inlets = [(g / f"wheel_inlet_{s}.stl", "#AAB2BD", 0.8) for s in "ab"]
    return [t for t in blades + hubs + shrouds + inlets if t[0].exists()]


def plot_mesh_surface_from_boundary(case: Path, path: Path, title: str):
    """Full boundary wireframe (no face decimation); z flipped, box off, no labels."""
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    pm = case / "constant/polyMesh"
    raw = (pm / "points").read_bytes()
    s = raw.decode("latin1", errors="ignore")
    m = re.search(r"\n(\d+)\n\(\n", s) or re.search(r"\n(\d+)\n\(", s)
    n = int(m.group(1))
    start = m.end()
    body = s[start:].split("\n)", 1)[0]
    pts = np.fromstring(body.replace("(", " ").replace(")", " "), sep=" ").reshape(n, 3)
    # display coords: invert z
    xyz = pts.copy()
    xyz[:, 2] *= -1.0

    btxt = (pm / "boundary").read_text()
    faces_txt = (pm / "faces").read_text(errors="ignore")
    fm = re.search(r"\n(\d+)\n\(\n", faces_txt) or re.search(r"\n(\d+)\n\(", faces_txt)
    nf = int(fm.group(1))
    fstart = fm.end()
    face_lines = [ln for ln in faces_txt[fstart:].split("\n)", 1)[0].split("\n") if ln]
    if len(face_lines) != nf:
        raise SystemExit(f"faces lines {len(face_lines)} != nFaces {nf}")

    patches = {}
    for name, block in re.findall(r"^\s{4}([A-Za-z0-9_]+)\n\s+\{([^}]+)\}", btxt, re.M):
        nn = re.search(r"nFaces\s+(\d+)", block)
        sf = re.search(r"startFace\s+(\d+)", block)
        if nn and sf:
            patches[name] = (int(sf.group(1)), int(nn.group(1)))
    want = {
        k: patches[k]
        for k in patches
        if any(t in k for t in ("BLADE", "HUB", "SHROUD", "WALL", "TONGUE", "INLET", "OUTLET", "AMI"))
    }
    edges = set()
    n_faces = 0
    for sf, nn in want.values():
        n_faces += nn
        for i in range(sf, sf + nn):
            ln = face_lines[i]
            ids = [int(x) for x in ln[ln.find("(") + 1 : ln.find(")")].split()]
            if len(ids) < 3:
                continue
            for a, b in zip(ids, ids[1:] + ids[:1]):
                edges.add((a, b) if a < b else (b, a))
    slog("mesh faces", n_faces, "unique edges", len(edges), "patches", len(want))

    e0 = np.fromiter((a for a, _ in edges), dtype=np.int64, count=len(edges))
    e1 = np.fromiter((b for _, b in edges), dtype=np.int64, count=len(edges))
    segs = np.stack([xyz[e0], xyz[e1]], axis=1)  # (E, 2, 3)

    # High-res + thin strokes: dense mesh only reads when many pixels per cell.
    mesh_dpi = 900
    fig = plt.figure(figsize=(FIG_W_IN * 1.6, FIG_W_IN * 1.25), dpi=mesh_dpi)
    ax = fig.add_subplot(111, projection="3d")
    ax.add_collection3d(
        Line3DCollection(
            segs,
            colors="0.0",
            linewidths=0.08,
            alpha=0.40,
            antialiaseds=False,
        )
    )
    ax.view_init(elev=24, azim=-60)
    ax.set_axis_off()
    try:
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        ax.xaxis.pane.set_edgecolor("none")
        ax.yaxis.pane.set_edgecolor("none")
        ax.zaxis.pane.set_edgecolor("none")
        ax.grid(False)
    except Exception:
        pass
    c = xyz.mean(axis=0)
    r = 0.50 * float(np.max(np.ptp(xyz, axis=0)))
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_zlim(c[2] - r, c[2] + r)
    try:
        ax.set_box_aspect((1, 1, 1))
    except Exception:
        pass
    fig.savefig(path, dpi=mesh_dpi, bbox_inches="tight", facecolor="white", pad_inches=0.02)
    _trim_white(path, pad=8)
    im = Image.open(path)
    im.load()
    dpi = im.info.get("dpi", (mesh_dpi, mesh_dpi))
    w, h = im.size
    im.crop((int(0.60 * w), int(0.30 * h), w, int(0.82 * h))).save(
        path.with_name(path.stem + "_zoom.png"), dpi=dpi
    )
    plt.close(fig)
    slog("mesh", path.name, "dpi", mesh_dpi)


def _blade_metal_mask_xy(x, y, rs, zs, ms, n_blades: int = 6, thicken=1.6):
    """Mask solid blades in xy using midspan PS/SS (true metal thickness)."""
    pitch = 2.0 * math.pi / max(int(n_blades), 1)
    raw = {}
    for key, fname in (("PS", "single_blade_ps.stl"), ("SS", "single_blade_ss.stl")):
        path = IMP_GROUPS / fname
        if not path.exists():
            continue
        cur = _midspan_curve_from_stl(path, rs, zs, ms)
        if cur is not None:
            raw[key] = cur
    if "PS" not in raw or "SS" not in raw:
        return np.zeros(np.asarray(x).shape, dtype=bool), [], []
    m_ps, th_ps = raw["PS"]
    m_ss, th_ss = raw["SS"]
    m_lo = max(float(m_ps.min()), float(m_ss.min()))
    m_hi = min(float(m_ps.max()), float(m_ss.max()))
    mg = np.linspace(m_lo, m_hi, 160)
    t_ps = np.interp(mg, m_ps, th_ps)
    t_ss = np.interp(mg, m_ss, th_ss)
    d = t_ps - t_ss
    d = d - pitch * np.round(d / pitch)
    t_ps = t_ss + d
    rg = np.interp(mg, ms, rs)
    mid = 0.5 * (t_ps + t_ss)
    half = 0.5 * np.abs(t_ps - t_ss) * float(thicken)
    # visual min half-thickness ~2.5 mm so blades read as solid gaps
    half = np.maximum(half, 0.0025 / np.maximum(rg, 1e-3))
    t_lo = mid - half
    t_hi = mid + half
    order = np.argsort(rg)
    rg_s = rg[order]
    t_lo_s, t_hi_s = t_lo[order], t_hi[order]
    t_ps_s, t_ss_s = t_ps[order], t_ss[order]
    rr = np.hypot(x, y)
    th = np.arctan2(y, x)
    in_r = (rr >= float(rg_s.min())) & (rr <= float(rg_s.max()))
    metal = np.zeros(np.asarray(x).shape, dtype=bool)
    outlines = []
    fills = []
    for k in range(n_blades):
        dth = 2.0 * math.pi * k / n_blades
        lo = np.interp(rr, rg_s, t_lo_s + dth, left=np.nan, right=np.nan)
        hi = np.interp(rr, rg_s, t_hi_s + dth, left=np.nan, right=np.nan)
        ok = in_r & np.isfinite(lo) & np.isfinite(hi)
        rel = np.mod(th - lo, 2.0 * math.pi)
        width = np.mod(hi - lo, 2.0 * math.pi)
        metal |= ok & (rel <= width)
        x_lo = rg_s * np.cos(t_lo_s + dth)
        y_lo = rg_s * np.sin(t_lo_s + dth)
        x_hi = rg_s * np.cos(t_hi_s + dth)
        y_hi = rg_s * np.sin(t_hi_s + dth)
        fills.append((
            np.concatenate([x_lo, x_hi[::-1]]),
            np.concatenate([y_lo, y_hi[::-1]]),
        ))
        outlines.append((rg_s * np.cos(t_ps_s + dth), rg_s * np.sin(t_ps_s + dth)))
        outlines.append((rg_s * np.cos(t_ss_s + dth), rg_s * np.sin(t_ss_s + dth)))
    return metal, outlines, fills


def plot_volume_cloud_zslice(
    C, field, path, title, cmap, clim=None, z0=None, n_blades=6, r_ami=None,
    rs=None, zs=None, ms=None,
):
    from scipy.interpolate import griddata
    from scipy.ndimage import gaussian_filter, median_filter
    from scipy.spatial import cKDTree

    if z0 is None:
        z0 = float(np.median(C[:, 2]))
    band = np.abs(C[:, 2] - z0) < 0.003
    x, y, v = C[band, 0], C[band, 1], field[band]
    if x.size < 200:
        band = np.abs(C[:, 2] - z0) < 0.006
        x, y, v = C[band, 0], C[band, 1], field[band]
    # subsample dense cloud for speed, keep coverage
    if x.size > 120000:
        rng = np.random.default_rng(0)
        sel = rng.choice(x.size, 120000, replace=False)
        x, y, v = x[sel], y[sel], v[sel]
    xi = np.linspace(x.min(), x.max(), 360)
    yi = np.linspace(y.min(), y.max(), 360)
    XX, YY = np.meshgrid(xi, yi)
    pts = np.column_stack([x, y])
    tree = cKDTree(pts)
    sample_d, _ = tree.query(pts, k=min(8, len(pts)))
    if sample_d.ndim == 1:
        soft = float(np.median(sample_d)) * 4.0
    else:
        soft = float(np.median(sample_d[:, 1])) * 4.0
    soft = float(np.clip(soft, 0.003, 0.008))
    qq = np.column_stack([XX.ravel(), YY.ravel()])
    # kNN IDW — avoid scipy.griddata segfaults on large clouds
    kk = min(8, len(pts))
    dknn, ix = tree.query(qq, k=kk)
    if kk == 1:
        dknn = dknn[:, None]
        ix = ix[:, None]
    d1 = dknn[:, 0].reshape(XX.shape)
    w = 1.0 / np.maximum(dknn, 1e-12) ** 2
    w /= np.sum(w, axis=1)[:, None]
    ZZ = np.sum(w * v[ix], axis=1).reshape(XX.shape)
    inside = d1 <= soft
    ZZ = np.where(inside, ZZ, np.nan)
    # light smooth inside fluid (kills grain from sparse cells)
    good = np.isfinite(ZZ)
    if good.any():
        fill = np.where(good, ZZ, np.nanmedian(ZZ[good]))
        fill = median_filter(fill, size=3)
        sm = gaussian_filter(fill, sigma=1.0)
        ZZ = np.where(good, sm, np.nan)
    metal = np.zeros(ZZ.size, dtype=bool)
    fills = []
    if rs is not None and zs is not None and ms is not None:
        metal, _outlines, fills = _blade_metal_mask_xy(
            XX.ravel(), YY.ravel(), rs, zs, ms, n_blades=n_blades
        )
        ZZ = ZZ.ravel()
        ZZ[metal] = np.nan
        ZZ = ZZ.reshape(XX.shape)
    if r_ami is not None and r_ami > 0:
        rr = np.hypot(XX, YY)
        ZZ = np.where(np.abs(rr - r_ami) < 0.0015, np.nan, ZZ)
    if clim is None:
        lo, hi = np.nanpercentile(ZZ[np.isfinite(ZZ)], [2, 98])
    else:
        lo, hi = clim
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = 0.0, 1.0
    fig, ax = plt.subplots(figsize=(FIG_W_IN, FIG_W_IN * 0.92), dpi=FIG_DPI)
    plt.rcParams.update({"font.size": 9})
    levels = np.linspace(lo, hi, 24)
    cf = ax.contourf(
        XX, YY, np.ma.masked_invalid(ZZ),
        levels=levels, cmap=cmap, extend="both", antialiased=True,
    )
    for xs, ys in fills:
        ax.fill(xs, ys, facecolor="white", edgecolor="k", lw=0.55, zorder=3)
    if r_ami is not None and r_ami > 0:
        ang = np.linspace(0.0, 2.0 * math.pi, 360)
        ax.plot(r_ami * np.cos(ang), r_ami * np.sin(ang), color="0.1", lw=0.9, ls="--", zorder=4)
    ax.set_aspect("equal")
    ax.set_axis_off()
    cb = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=9)
    fig.savefig(path, bbox_inches="tight", facecolor="white", pad_inches=0.02)
    plt.close(fig)
    slog(
        "cloud", path.name, "z0", z0, "clim", lo, hi,
        "soft", soft, "metal_frac", float(np.mean(metal)) if metal.size else 0.0,
    )


def main():
    global TIME
    if CASE.exists():
        TIME = _latest_time(CASE)
    OUT.mkdir(parents=True, exist_ok=True)
    slog("time", TIME)
    rs, zs, ms, zb = midspan_curve(GEOM)
    pitch = 2.0 * math.pi / zb
    n_cells = read_owner_ncells(CASE / "constant/polyMesh")
    C = read_vol_vector(CASE / TIME / "C")[:n_cells]
    p = read_vol_scalar(CASE / TIME / "p")[:n_cells]
    alpha = read_vol_scalar(CASE / TIME / "alpha.water")[:n_cells]
    U = read_vol_vector(CASE / TIME / "U")[:n_cells]
    magU = np.linalg.norm(U, axis=1)
    vapor = 1.0 - alpha

    r, theta, m, dist, _ = project_to_span(C, rs, zs, ms)
    tol = 0.0015
    mask = dist <= tol
    if mask.sum() < 3000:
        mask = dist <= tol * 2.5
    mask &= (r >= rs.min() - 0.001) & (r <= rs.max() + 0.001)
    slog("span samples", int(mask.sum()))

    outlines = blade_outline_b2b(rs, zs, ms, pitch)

    plot_b2b_planar(
        m[mask], theta[mask], p[mask],
        OUT / "b2b_span05_pressure.png",
        "blade passage, unwrapped, span=0.5, static p [Pa]",
        "coolwarm", outlines=outlines, pitch=pitch,
    )
    plot_b2b_planar(
        m[mask], theta[mask], magU[mask],
        OUT / "b2b_span05_velocity.png",
        "blade passage, unwrapped, span=0.5, |U| [m/s]",
        "viridis", outlines=outlines, pitch=pitch,
    )
    plot_b2b_planar(
        m[mask], theta[mask], vapor[mask],
        OUT / "b2b_span05_cavitation.png",
        "blade passage, unwrapped, span=0.5, vapour volume fraction (1-alpha) [-]",
        "YlOrRd",
        clim=(0.0, 0.02),
        outlines=outlines, pitch=pitch,
    )
    # The cavity sits on the shroud side of the mean line, just downstream of the LE,
    # about 13 mm off span=0.5. The midspan sheet and the six-blade plan view miss it.
    _, _, _, dist_le, _ = project_to_span(C, rs, zs - 0.013, ms)
    mask_le = (dist_le <= tol) & (r >= rs.min() - 0.001) & (r <= rs.max() + 0.001)
    if mask_le.sum() < 3000:
        mask_le = (dist_le <= tol * 2.5) & (r >= rs.min() - 0.001) & (r <= rs.max() + 0.001)
    slog("le-span samples", int(mask_le.sum()), "vmax", float(vapor[mask_le].max()) if mask_le.any() else 0.0)
    r_le, theta_le, m_le, _, _ = project_to_span(C, rs, zs - 0.013, ms)
    # LE vapour (red spots) on the same full-passage frame as midspan b2b.
    plot_b2b_planar(
        m_le[mask_le], theta_le[mask_le], vapor[mask_le],
        OUT / "b2b_le_cavitation.png",
        "blade passage, shroud side of mean line, vapour at the leading edge",
        "YlOrRd",
        clim=(0.0, 5e-4),
        outlines=outlines, pitch=pitch,
        median_size=3, smooth_sigma=0.6,
        m_lim="outline",
        empty_fill=0.0,
    )

    imp_surfs = _impeller_surface_stls()
    if imp_surfs:
        plot_stl_3d(imp_surfs, OUT / "geom3d_impeller.png", elev=28, azim=-48, max_tris=45000)
    elif (ROOT / "out/impeller/impeller_fluid_wheel.stl").exists():
        plot_stl_3d(
            [(ROOT / "out/impeller/impeller_fluid_wheel.stl", "#2F6F8F", 0.55)],
            OUT / "geom3d_impeller.png", elev=28, azim=-48,
        )
    if VOL_STL.exists():
        plot_stl_3d([(VOL_STL, "#D4A373", 0.95)], OUT / "geom3d_volute.png", elev=22, azim=-35, max_tris=50000)
        if imp_surfs:
            plot_stl_3d(
                imp_surfs + [(VOL_STL, "#C9783F", 0.55)],
                OUT / "geom3d_stage.png",
                elev=30, azim=-42, max_tris=35000,
            )

    try:
        plot_mesh_surface_from_boundary(
            CASE, OUT / "mesh3d_coupled_surface.png", "3D mesh, coupled-case boundary surface"
        )
    except Exception as exc:
        slog("mesh failed", repr(exc))

    # One common midspan z for pressure / velocity / cavitation clouds.
    z_mid = float(np.median(C[mask, 2]))
    slog("cloud z_mid", z_mid)
    g = json.loads(GEOM.read_text())
    r_ami = float(g.get("r2_m") or (0.5 * float(g.get("d2_mm", 0.0)) * 1e-3))
    plot_volume_cloud_zslice(
        C, p, OUT / "cloud3d_pressure_zslice.png",
        f"field, z≈{z_mid*1e3:.1f} mm slice, static p [Pa]", "coolwarm",
        z0=z_mid, n_blades=zb, r_ami=r_ami, rs=rs, zs=zs, ms=ms,
    )
    plot_volume_cloud_zslice(
        C, magU, OUT / "cloud3d_velocity_zslice.png",
        f"field, z≈{z_mid*1e3:.1f} mm slice, |U| [m/s]", "viridis",
        z0=z_mid, n_blades=zb, r_ami=r_ami, rs=rs, zs=zs, ms=ms,
    )
    # Sparse inception: fixed tight vmax (same midspan z as p/|U|) so cavity shows.
    plot_volume_cloud_zslice(
        C, vapor, OUT / "cloud3d_cavitation_zslice.png",
        f"field, z≈{z_mid*1e3:.1f} mm slice, vapour fraction (1-alpha)",
        "YlOrRd",
        clim=(0.0, 5e-4), z0=z_mid,
        n_blades=zb, r_ami=r_ami, rs=rs, zs=zs, ms=ms,
    )

    meta = {
        "time": TIME,
        "n_span_samples": int(mask.sum()),
        "pitch_rad": pitch,
        "figures": sorted(p.name for p in OUT.glob("*.png")),
    }
    (OUT / "final_figs_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    slog("done", meta["figures"])


if __name__ == "__main__":
    main()
