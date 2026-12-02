# =====================================================================
#  Clear Edition  ·  Doctor Zhong Shijie 开发
# =====================================================================
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT = Path(__file__).resolve().parents[1]  # clear/
OUT = Path(__file__).resolve().parent       # clear/figures/
FIG_W_IN = 10.0 / 2.54


def setup_font():
    plt.rcParams["font.size"] = 9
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


def slog(*a):
    print("[design-figs]", *a, flush=True)


def load_passage(task, geom):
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
    return pp.passage_build(case, None, verbose=False)


def _point_at_frac(poly: np.ndarray, frac: float) -> tuple[float, float]:
    d = np.hypot(np.diff(poly[:, 0]), np.diff(poly[:, 1]))
    m = np.concatenate([[0.0], np.cumsum(d)])
    s = float(frac) * float(m[-1])
    return float(np.interp(s, m, poly[:, 0])), float(np.interp(s, m, poly[:, 1]))


def fig_meridional(geom, path):
    hub = np.asarray(geom["hub"], float)
    shr = np.asarray(geom["shroud"], float)
    le_frac = float(geom.get("le_frac", 0.0) or 0.0)
    fig, ax = plt.subplots(figsize=(FIG_W_IN, FIG_W_IN * 0.92), dpi=200)
    ax.plot(hub[:, 0], hub[:, 1], "k-", lw=2.0, label="hub")
    ax.plot(shr[:, 0], shr[:, 1], "k-", lw=2.0, label="shroud")
    for s, ls in ((0.25, "--"), (0.5, "-"), (0.75, "--")):
        z = (1 - s) * hub[:, 0] + s * shr[:, 0]
        r = (1 - s) * hub[:, 1] + s * shr[:, 1]
        ax.plot(z, r, color="0.45", ls=ls, lw=1.1, label=f"span={s:g}")
    z_h, r_h = _point_at_frac(hub, le_frac)
    z_s, r_s = _point_at_frac(shr, le_frac)
    ax.plot([z_h, z_s], [r_h, r_s], "o-", color="#2F6F8F", ms=4, label="LE")
    ax.plot([hub[-1, 0], shr[-1, 0]], [hub[-1, 1], shr[-1, 1]], "s-", color="#C9783F", ms=4, label="TE")
    ax.annotate(
        rf"LE, $m^*={le_frac:g}$",
        xy=(z_s, r_s),
        xytext=(z_s - 2.0, r_s + 8.0),
        textcoords="data",
        ha="right",
        va="bottom",
        fontsize=9,
        color="#2F6F8F",
    )
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"$z$ [mm]")
    ax.set_ylabel(r"$r$ [mm]")
    ax.grid(True, alpha=0.3)
    fig.subplots_adjust(left=0.14, right=0.62, bottom=0.14, top=0.97)
    ax.legend(
        fontsize=8,
        loc="center left",
        bbox_to_anchor=(1.04, 0.5),
        borderaxespad=0.0,
        frameon=True,
    )
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    slog("wrote", path.name)


def fig_wrap_and_beta(P, path_wrap, path_beta, path_thick):
    ns = P.r.shape[0]
    imid = ns // 2
    j0, j1 = P.j0, P.j1
    r = P.r[imid, :]
    z = P.z[imid, :]
    dm = np.zeros_like(r)
    dm[1:] = np.hypot(np.diff(r), np.diff(z))
    m = np.cumsum(dm) * 1e3
    th = np.degrees(P.theta[imid, :])
    beta = np.degrees(P.beta[imid, :])
    thick = P.thick[imid, :] * 1e3

    fig, ax = plt.subplots(figsize=(FIG_W_IN, FIG_W_IN*0.55), dpi=200)
    ax.plot(m, th, "k-", lw=2.0, label=r"$\theta(m)=\int dm/(r\tan\beta)$")
    ax.axvspan(m[j0], m[j1], color="#2F6F8F", alpha=0.12, label="blade chord")
    ax.axhline(th[j1] - th[j0], color="#C9783F", ls="--", lw=1.2,
               label=f"wrap ≈ {th[j1]-th[j0]:.1f} deg")
    ax.set_xlabel(r"$m$ [mm]")
    ax.set_ylabel(r"$\theta$ [deg]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path_wrap, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    slog("wrote", path_wrap.name)

    fig, ax = plt.subplots(figsize=(FIG_W_IN, FIG_W_IN*0.55), dpi=200)
    s = (m - m[j0]) / max(m[j1] - m[j0], 1e-12)
    i_hub = int(np.argmin(P.r[:, j0]))
    i_shr = int(np.argmax(P.r[:, j0]))
    b_hub = np.degrees(P.beta[i_hub, :])
    b_shr = np.degrees(P.beta[i_shr, :])
    ax.plot(s[j0:j1 + 1], b_hub[j0:j1 + 1], color="0.45", lw=1.2, label="hub")
    ax.plot(s[j0:j1 + 1], b_shr[j0:j1 + 1], color="0.45", ls="--", lw=1.2, label="shroud")
    ax.plot(s[j0:j1 + 1], beta[j0:j1 + 1], "k-", lw=2.0, label=r"$\beta(s)$ midspan")
    ax.set_xlabel(r"$s$ [-]")
    ax.set_ylabel(r"$\beta$ [deg]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="center right")
    fig.tight_layout()
    fig.savefig(path_beta, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    slog("wrote", path_beta.name)

    fig, ax = plt.subplots(figsize=(FIG_W_IN, FIG_W_IN*0.55), dpi=200)
    ax.plot(s[j0:j1 + 1], thick[j0:j1 + 1], "k-", lw=2.0, label="midspan thickness")
    ax.axhline(float(np.max(thick[j0:j1 + 1])), color="#C9783F", ls="--", lw=1.0,
               label=f"tmax≈{np.max(thick[j0:j1+1]):.2f} mm")
    ax.set_xlabel(r"$s$ [-]")
    ax.set_ylabel(r"$t$ [mm]")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path_thick, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    slog("wrote", path_thick.name)


def fig_velocity_triangle(geom, task, path):
    u2 = float(geom["u2"])
    A2 = float(geom["A2_mm2"]) * 1e-6
    Q = float(task["Q_m3s"])
    cm2 = Q / A2
    beta2 = math.radians(float(geom["beta2_deg"]))
    wu2 = cm2 / math.tan(beta2)
    vu2 = u2 - wu2
    fig, ax = plt.subplots(figsize=(FIG_W_IN, FIG_W_IN*0.75), dpi=200)
    O = np.array([0.0, 0.0])
    ax.annotate("", xy=(u2, 0), xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", lw=2.0, color="#2F6F8F"))
    ax.text(u2 * 0.55, -0.08 * u2, r"$u_2$", color="#2F6F8F", fontsize=12)
    ax.annotate("", xy=(u2, cm2), xytext=(u2, 0),
                arrowprops=dict(arrowstyle="->", lw=2.0, color="#C9783F"))
    ax.text(u2 + 0.03 * u2, cm2 * 0.45, r"$c_{m2}$", color="#C9783F", fontsize=12)
    ax.annotate("", xy=(vu2, cm2), xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", lw=2.2, color="k"))
    ax.text(vu2 * 0.45, cm2 * 0.55, r"$c_2$", fontsize=12)
    ax.annotate("", xy=(vu2, cm2), xytext=(u2, 0),
                arrowprops=dict(arrowstyle="->", lw=2.0, color="#5B8C5A"))
    ax.text(0.5 * (u2 + vu2), 0.55 * cm2, r"$w_2$", color="#5B8C5A", fontsize=12)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"$c_{u}$ [m/s]")
    ax.set_ylabel(r"$c_{m}$ [m/s]")
    ax.grid(True, alpha=0.3)
    ax.text(0.02, 0.98,
            f"u2={u2:.2f} m/s\ncm2={cm2:.2f} m/s\nβ2={geom['beta2_deg']:.2f}°\nvu2≈{vu2:.2f} m/s",
            transform=ax.transAxes, va="top", fontsize=9,
            bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.9))
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    slog("wrote", path.name)


def _xy(points) -> tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(points, float)
    if pts.size == 0:
        return np.empty(0), np.empty(0)
    return pts[:, 0], pts[:, 1]


def fig_volute_area_spiral(path, volute: dict | None = None):
    """Same construction as window9 draw_area / draw_spiral. No figure title."""
    if volute is None:
        design = json.loads((ROOT / "out/volute/volute_design.json").read_text())
        volute = design["volute"]
    r2 = float(volute["R2_mm"])
    r3 = float(volute["r3_mm"])
    sections = list(volute.get("sections_8") or [])
    accent, muted, ink = "#0F4A85", "#6C6C6C", "#292929"

    fig, axes = plt.subplots(1, 2, figsize=(2 * FIG_W_IN, FIG_W_IN * 1.05), dpi=200)
    fig.patch.set_facecolor("white")

    ax = axes[0]
    th = [float(s["theta_deg"]) for s in sections]
    area = [float(s["A_mm2"]) / 100.0 for s in sections]
    ax.plot(th, area, "-o", color=accent, lw=1.4, ms=3.4, label=r"$A(\theta)$")
    ax.plot(th, [area[-1] * t / 360.0 for t in th], lw=0.9, ls=(0, (4, 3)),
            color=muted, label=r"$A\propto\theta$")
    ax.set_xlabel(r"周向角 $\theta$ / °")
    ax.set_ylabel(r"截面面积 / cm$^{2}$")
    ax.set_xlim(0, 360)
    ax.set_ylim(0, max(area) * 1.18 if area else 1.0)
    ax.grid(True, color="#EDEDED", lw=0.6)
    ax.tick_params(direction="in", labelsize=9)
    ax.legend(loc="upper left", fontsize=9, frameon=True,
              facecolor="white", edgecolor="none", framealpha=1.0)

    fig.delaxes(axes[0])
    ax = axes[1]
    ax.set_aspect("equal", adjustable="box")
    circ = np.linspace(0.0, 2.0 * math.pi, 361)
    ax.plot(r3 * np.cos(circ), r3 * np.sin(circ), color=muted, lw=0.9,
            ls=(0, (4, 3)), label="基圆")
    ax.plot(r2 * np.cos(circ), r2 * np.sin(circ), color=ink, lw=0.8,
            ls=(0, (2, 3)), label="叶轮出口")
    reach = [r3, r2]
    wall = volute.get("wall_xy") or []
    if wall:
        x, y = _xy(wall)
        ax.plot(x, y, color=accent, lw=1.5, label=r"外壳线")
        reach.extend([float(np.max(np.abs(x))), float(np.max(np.abs(y)))])
    for s in sections:
        t = math.radians(float(s["theta_deg"]))
        h = float(s.get("h_mm") or 2.0 * float(s["rho_mm"]))
        rr = 0.5 * h
        cx, cy = (r3 + rr) * math.cos(t), (r3 + rr) * math.sin(t)
        a = np.linspace(0.0, 2.0 * math.pi, 64)
        ax.plot(cx + rr * np.cos(a), cy + rr * np.sin(a), color=accent, lw=0.9)
        ax.plot([r3 * math.cos(t), cx + rr * math.cos(t)],
                [r3 * math.sin(t), cy + rr * math.sin(t)],
                color="#B8C8D8", lw=0.5, ls=(0, (1, 3)))
        ax.plot([cx], [cy], ".", ms=2.5, color=accent)
        reach.extend([abs(cx) + rr, abs(cy) + rr])
    cl = volute.get("centerline") or []
    if cl:
        pts = np.asarray(cl, float)
        ax.plot(pts[:, 0], pts[:, 1], color=accent, lw=1.1, alpha=0.55,
                ls=(0, (6, 2)), label="螺旋中线")
        reach.extend(np.max(np.abs(pts[:, :2]), axis=0).tolist())
    tg = volute.get("tongue") or {}
    if tg:
        tip = tg.get("tip_pt_mm") or [r3, 0.0, 0.0]
        ax.plot([0.0, float(tip[0])], [0.0, float(tip[1])], color=ink,
                lw=0.8, ls=(0, (7, 3)), alpha=0.8)
        ax.plot([float(tip[0])], [float(tip[1])], marker="v", ms=5.5,
                color="#C0392B", zorder=6)
        ax.annotate("隔舌", (float(tip[0]), float(tip[1])),
                    textcoords="offset points", xytext=(8, 6),
                    ha="left", va="bottom", fontsize=9, color="#C0392B")
        reach.extend([abs(float(tip[0])), abs(float(tip[1]))])
    dv = volute.get("diffuser") or {}
    if dv.get("outline"):
        for key in ("inner", "outer"):
            xy = dv["outline"].get(key) or []
            if not xy:
                continue
            x, y = _xy(xy)
            ax.plot(x, y, color="#7A5C00", lw=1.0,
                    ls="-" if key == "outer" else (0, (5, 2)))
            reach.extend([float(np.max(np.abs(x))), float(np.max(np.abs(y)))])
    ax.tick_params(direction="in", labelsize=9)
    ax.grid(True, color="#EDEDED", lw=0.6)
    ax.set_xlabel(r"$x$ / mm")
    ax.set_ylabel(r"$y$ / mm")
    lim = max(float(volute.get("r_outer_max_mm") or 0.0), max(reach)) * 1.06
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), ncol=1,
              fontsize=8, frameon=False, handlelength=2.0)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.22, top=0.97, wspace=0.28)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    slog("wrote", path.name)


def main():
    setup_font()
    OUT.mkdir(parents=True, exist_ok=True)
    fig_volute_area_spiral(OUT / "volute_area_spiral.png",
                           json.loads((ROOT / "out/volute/volute_design.json").read_text())["volute"])
    task = json.loads((ROOT / "out/inputs/task.json").read_text())
    geom = json.loads((ROOT / "out/inputs/geometry.json").read_text())
    fig_meridional(geom, OUT / "design_meridional.png")
    fig_velocity_triangle(geom, task, OUT / "design_velocity_triangle.png")
    P = load_passage(task, geom)
    fig_wrap_and_beta(
        P,
        OUT / "design_wrap_integral.png",
        OUT / "design_beta_profile.png",
        OUT / "design_thickness.png",
    )
    slog("done")


if __name__ == "__main__":
    main()
