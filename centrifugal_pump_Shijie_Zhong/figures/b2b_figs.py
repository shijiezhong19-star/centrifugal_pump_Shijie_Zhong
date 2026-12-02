# =====================================================================
#  Clear Edition  ·  Doctor Zhong Shijie 开发
# =====================================================================
"""真正的叶片通道平面展开（相对中弧线）：span=0.5 压力/速度/空化。"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter, median_filter
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "out/cavitation_v1/openfoam"
OUT = Path(__file__).resolve().parent
TIME = "1000"


def slog(*a):
    print("[b2b]", *a, flush=True)


def setup_font():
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
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
            plt.rcParams["axes.unicode_minus"] = False
            return


def _is_ascii(raw: bytes) -> bool:
    return b"format      ascii" in raw[:4096] or b"format     ascii" in raw[:4096]


def read_vol_scalar(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    s = raw.decode("latin1", errors="ignore")
    m = re.search(
        r"internalField\s+nonuniform\s+List<scalar>\s*\n?\s*(\d+)\s*\n?\(\n(.*?)\n\)\s*;",
        s,
        re.S,
    )
    n = int(m.group(1))
    vals = np.fromstring(m.group(2), sep=" ", dtype=float)
    assert vals.size == n
    return vals


def read_vol_vector(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    s = raw.decode("latin1", errors="ignore")
    m = re.search(
        r"internalField\s+nonuniform\s+List<vector>\s*\n?\s*(\d+)\s*\n?\(\n(.*?)\n\)\s*;",
        s,
        re.S,
    )
    n = int(m.group(1))
    vals = np.fromstring(m.group(2).replace("(", " ").replace(")", " "), sep=" ", dtype=float)
    return vals.reshape(n, 3)


def read_ncells(pm: Path) -> int:
    txt = (pm / "owner").read_text(errors="ignore")
    return int(re.search(r"nCells:\s*(\d+)", txt).group(1))


def midspan_meridian(geom: dict):
    hub = np.asarray(geom["hub"], float)
    shr = np.asarray(geom["shroud"], float)
    n = min(len(hub), len(shr))
    rs, zs, ms = [], [], []
    macc = 0.0
    for i in range(n):
        z = 0.5 * (hub[i, 0] + shr[i, 0]) * 1e-3
        r = 0.5 * (hub[i, 1] + shr[i, 1]) * 1e-3
        if i:
            macc += float(np.hypot(r - rs[-1], z - zs[-1]))
        rs.append(r)
        zs.append(z)
        ms.append(macc)
    return np.asarray(rs), np.asarray(zs), np.asarray(ms)


def build_camber_curves(task, geom, rs, zs, ms):
    """Camber PS/SS; m mapped onto geometry midspan arc (same as field)."""
    sys.path.insert(0, str(ROOT / "program"))
    import pumpython as pp

    g = dict(geom)
    w = g["walls"]
    g["walls"] = {
        "t": np.asarray(w["t"], float),
        "hub": np.asarray(w["hub"], float),
        "shroud": np.asarray(w["shroud"], float),
    }
    case = pp.DesignCase(
        pp.throughflow_input(task, g),
        int(g["z_main"]),
        int(g["split"]),
        float(g["m_cut1"]),
        float(g["m_cut2"]),
        float(g["k_split"]),
        float(g.get("le_frac", 0) or 0),
    )
    P = pp.passage_build(case, None, verbose=False)
    imid = P.r.shape[0] // 2
    j0, j1 = P.j0, P.j1
    th_c = np.asarray(P.theta[imid, j0 : j1 + 1], float)
    r = np.asarray(P.r[imid, j0 : j1 + 1], float)
    t = np.asarray(P.thick[imid, j0 : j1 + 1], float)
    dth = 0.5 * t / np.maximum(r, 1e-9)
    pitch = float(P.dtheta)
    m = np.interp(r, rs, ms)
    return {
        "m": m,
        "th_c": th_c,
        "th_ps": th_c - dth,
        "th_ss": th_c + dth,
        "r": r,
        "pitch": pitch,
    }


def project_field_to_camber_relative(C, field, camber, rs, zs, ms, tol=0.0018):
    x, y, z = C[:, 0], C[:, 1], C[:, 2]
    r = np.hypot(x, y)
    theta = np.arctan2(y, x)
    # project to midspan m via nearest meridian station
    idx = np.clip(np.searchsorted(rs, r) - 1, 0, len(rs) - 2)
    r0, r1 = rs[idx], rs[idx + 1]
    z0, z1 = zs[idx], zs[idx + 1]
    m0, m1 = ms[idx], ms[idx + 1]
    den = np.where(np.abs(r1 - r0) < 1e-14, 1.0, r1 - r0)
    tt = np.clip((r - r0) / den, 0.0, 1.0)
    z_mid = z0 + tt * (z1 - z0)
    m = m0 + tt * (m1 - m0)
    dist = np.abs(z - z_mid)
    mask = dist <= tol
    if mask.sum() < 4000:
        mask = dist <= tol * 2.5
    # impeller radial extent
    mask &= (r >= float(camber["r"].min()) - 0.003) & (r <= float(camber["r"].max()) + 0.003)

    m_s = m[mask]
    th_s = theta[mask]
    val = field[mask]

    # camber theta at sample m (extrapolate constantly outside blade)
    mb, thc = camber["m"], camber["th_c"]
    th_cam = np.interp(m_s, mb, thc, left=thc[0], right=thc[-1])
    # relative angle wrapped to (-pi, pi], then / pitch -> (-0.5,0.5] for one passage
    d = th_s - th_cam
    d = (d + np.pi) % (2 * np.pi) - np.pi
    # also try +k*pitch nearest to camber family: already relative to local camber of one blade
    # For 6 blades, fold into one pitch around camber:
    pitch = camber["pitch"]
    thr = d / pitch
    thr = thr - np.round(thr)  # (-0.5, 0.5]
    return m_s, thr, val, pitch


def plot_b2b(m, thr, val, camber, path, title, cmap, clim=None):
    pitch = camber["pitch"]
    # blank metal
    dth_ps = np.interp(m, camber["m"], camber["th_ps"] - camber["th_c"], left=0, right=0) / pitch
    dth_ss = np.interp(m, camber["m"], camber["th_ss"] - camber["th_c"], left=0, right=0) / pitch
    lo = np.minimum(dth_ps, dth_ss)
    hi = np.maximum(dth_ps, dth_ss)
    # keep fluid outside metal (with tiny margin)
    fluid = ~((thr >= lo - 0.002) & (thr <= hi + 0.002) & (m >= camber["m"][0]) & (m <= camber["m"][-1]))
    # but near LE/TE metal thin — still ok
    m_f, thr_f, val_f = m[fluid], thr[fluid], val[fluid]

    m_min, m_max = float(np.percentile(m_f, 1)), float(np.percentile(m_f, 99))
    keep = (m_f >= m_min) & (m_f <= m_max) & np.isfinite(val_f)
    m_f, thr_f, val_f = m_f[keep], thr_f[keep], val_f[keep]

    nm, nt = 280, 200
    mg = np.linspace(m_min, m_max, nm)
    tg = np.linspace(-0.5, 0.5, nt)
    MM, TT = np.meshgrid(mg, tg)
    scale = m_max - m_min + 1e-12
    pts = np.column_stack([m_f / scale, thr_f])
    Z = griddata(pts, val_f, (MM / scale, TT), method="linear")
    bad = ~np.isfinite(Z)
    if bad.any():
        Znear = griddata(pts, val_f, (MM / scale, TT), method="nearest")
        tree = cKDTree(pts)
        d, _ = tree.query(np.column_stack([(MM / scale).ravel(), TT.ravel()]), k=1)
        d = d.reshape(MM.shape)
        Z = np.where(bad & (d < 0.04), Znear, Z)

    # mask metal band on grid
    dth_ps_g = np.interp(mg, camber["m"], camber["th_ps"] - camber["th_c"], left=np.nan, right=np.nan) / pitch
    dth_ss_g = np.interp(mg, camber["m"], camber["th_ss"] - camber["th_c"], left=np.nan, right=np.nan) / pitch
    lo_g = np.minimum(dth_ps_g, dth_ss_g)
    hi_g = np.maximum(dth_ps_g, dth_ss_g)
    metal = np.isfinite(lo_g) & (TT >= lo_g[None, :] - 0.0) & (TT <= hi_g[None, :] + 0.0)
    Z = np.where(metal, np.nan, Z)

    # light smoothing for presentation (preserve NaNs / metal)
    good = np.isfinite(Z)
    Zs = Z.copy()
    if good.any():
        fill = np.where(good, Z, np.nanmedian(Z[good]))
        fill = median_filter(fill, size=3)
        sm = gaussian_filter(fill, sigma=1.1)
        Zs = np.where(good, sm, np.nan)

    if clim is None:
        lo_v, hi_v = np.nanpercentile(Zs[np.isfinite(Zs)], [2, 98])
    else:
        lo_v, hi_v = clim

    fig, ax = plt.subplots(figsize=(10.0, 4.8), dpi=220)
    levels = np.linspace(lo_v, hi_v, 24)
    cf = ax.contourf(
        MM * 1e3, TT, np.ma.masked_invalid(Zs),
        levels=levels, cmap=cmap, extend="both", antialiased=True,
    )
    try:
        ax.contour(MM * 1e3, TT, np.nan_to_num(Zs, nan=float(np.nanmean(Zs[np.isfinite(Zs)]))),
                   levels=levels[::2], colors="k", linewidths=0.2, alpha=0.25)
    except Exception:
        pass
    mb = camber["m"]
    th_ps = (camber["th_ps"] - camber["th_c"]) / pitch
    th_ss = (camber["th_ss"] - camber["th_c"]) / pitch
    ax.fill_between(mb * 1e3, th_ps, th_ss, color="white", zorder=3)
    ax.plot(mb * 1e3, th_ps, "k-", lw=2.0, label="PS", zorder=4)
    ax.plot(mb * 1e3, th_ss, "k-", lw=2.0, label="SS", zorder=4)
    ax.plot([mb[0] * 1e3, mb[0] * 1e3], [th_ps[0], th_ss[0]], "k-", lw=2.0, zorder=4)
    ax.plot([mb[-1] * 1e3, mb[-1] * 1e3], [th_ps[-1], th_ss[-1]], "k-", lw=2.0, zorder=4)
    ax.axhline(-0.5, color="0.45", ls="--", lw=0.8)
    ax.axhline(0.5, color="0.45", ls="--", lw=0.8)
    ax.set_xlim(m_min * 1e3, m_max * 1e3)
    ax.set_ylim(-0.5, 0.5)
    ax.set_xlabel("子午方向 m [mm]")
    ax.set_ylabel(r"相对节距  $(\theta-\theta_c)/pitch$  [-]")
    ax.set_title(title, fontsize=12)
    ax.legend(loc="upper left", frameon=True, fontsize=9)
    cb = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.02)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    slog("wrote", path.name, "clim", float(lo_v), float(hi_v), "samples", int(m_f.size))


def main():
    setup_font()
    OUT.mkdir(parents=True, exist_ok=True)
    task = json.loads((ROOT / "out/inputs/task.json").read_text())
    geom = json.loads((ROOT / "out/inputs/geometry.json").read_text())
    rs, zs, ms = midspan_meridian(geom)
    camber = build_camber_curves(task, geom, rs, zs, ms)
    slog(
        "camber m mm",
        float(camber["m"][0] * 1e3),
        float(camber["m"][-1] * 1e3),
        "wrap deg",
        float(np.degrees(camber["th_c"][-1] - camber["th_c"][0])),
    )

    n_cells = read_ncells(CASE / "constant/polyMesh")
    C = read_vol_vector(CASE / TIME / "C")[:n_cells]
    p = read_vol_scalar(CASE / TIME / "p")[:n_cells]
    alpha = read_vol_scalar(CASE / TIME / "alpha.water")[:n_cells]
    U = read_vol_vector(CASE / TIME / "U")[:n_cells]
    magU = np.linalg.norm(U, axis=1)
    vapor = 1.0 - alpha

    for name, field, cmap, clim, title in (
        ("b2b_span05_pressure.png", p, "coolwarm", None, "叶片通道平面展开 · span=0.5 · 静压 p [Pa]"),
        ("b2b_span05_velocity.png", magU, "viridis", None, "叶片通道平面展开 · span=0.5 · 速度 |U| [m/s]"),
        ("b2b_span05_cavitation.png", vapor, "YlOrRd", (0.0, max(0.02, float(np.nanpercentile(vapor, 99.5)))),
         "叶片通道平面展开 · span=0.5 · 蒸汽分数 (1−α) [-]"),
    ):
        m, thr, val, _ = project_field_to_camber_relative(C, field, camber, rs, zs, ms)
        plot_b2b(m, thr, val, camber, OUT / name, title, cmap, clim=clim)
    slog("done")


if __name__ == "__main__":
    main()
