#!/usr/bin/env python3
# =====================================================================
#  Clear Edition  ·  Doctor Zhong Shijie 开发
# =====================================================================
"""Clip the MRF zone in `constant/polyMesh/cellZones` to r <= r_cut so the outlet extension leaves the rotating zone.

Why this step
--------------
`release/pipeline.prepare_solver_case` writes `cellLabels` as `range(0, n_cells)`
-- the whole fluid domain. The radial extension past the impeller exit then rotates with the MRF: its hub and shroud faces are
`symmetry` (free slip), which in the rotating frame is a moving wall that spins with the rotor and, by disk friction, drags the swirl
from -17.7 m/s toward 0. On v1 that cost about 5.15 m of head (see out/station_report.md).

Requested change: shorten the extension or take it out of the MRF. Shortening to ext_out≈2 mm was tried
(out/overall_v3): the outlet station did fall back to r2, but the thick trailing edge t_te=1.5 mm hit the
outlet boundary before the wake closed. The p residual entered a limit cycle and head swung between -27 m and +23 m, so it did not converge.
This script takes the second path: keep the extension long enough for the wake to close and the solve to converge, but move it out of the MRF.

Method
----
Clip `cellLabels` of the `impeller` cellZone by cell-centre radius:
Cells whose centre has r > r_cut leave every cellZone, so OpenFOAM treats them as stationary.
`constant/MRFProperties` still points at the same `cellZone impeller` and is left unchanged.

The cell centre is the mean of its face centres (within 1% of the true centre on a hex mesh,
far inside the clip tolerance).

Usage
----
    python3 design/mrf_zone_cut.py <of_dir> <r_cut_mm> [--zone impeller]
    python3 design/mrf_zone_cut.py out/overall_v4/openfoam 118.0
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

FORBIDDEN = (
    "psi_phi_sigma_of",
    "design_from_psi_phi_sigma",
    "sigma_of_r2",
    "sigma_wiesner",
    "closed_form_A",
    "step2_close_exit",
    "run_pipeline",
)


def assert_forbidden_clean() -> None:
    """Static check: this file must not call a forbidden symbol (the FORBIDDEN list itself may appear as a literal)."""
    src = Path(__file__).read_text(encoding="utf-8")
    for name in FORBIDDEN:
        if f"{name}(" in src:
            raise AssertionError(f"this file calls a forbidden symbol {name}()")
        if f"K.{name}" in src:
            raise AssertionError(f"this file references pumpython.{name}")
    print("[guard] forbidden-symbol check CLEAN")




def _paren_block(txt: str, start: int = 0) -> str:
    """Return the text inside the parenthesis that starts at txt.find('(', start)."""
    i = txt.index("(", start)
    depth = 0
    for j in range(i, len(txt)):
        if txt[j] == "(":
            depth += 1
        elif txt[j] == ")":
            depth -= 1
            if depth == 0:
                return txt[i + 1:j]
    raise ValueError("unbalanced parentheses")


def _count_and_body(txt: str):
    """polyMesh points/faces headers have no `nPoints:`/`nFaces:` entry,
    only a bare count before the first `(`. """
    i = txt.index("(")
    head = txt[:i]
    count = int(re.findall(r"(\d+)", head)[-1])
    return count, _paren_block(txt, i)


def _read_faces(path: Path):
    """The faces file body is compact, `4(4 10 23 44)`, so split() cannot parse it."""
    n, body = _count_and_body(path.read_text(encoding="utf-8"))
    lens = np.empty(n, dtype=np.int64)
    verts = np.empty(n, dtype=object)
    for k, m in enumerate(re.finditer(r"(\d+)\(([^)]*)\)", body)):
        toks = m.group(2).split()
        lens[k] = int(m.group(1))
        verts[k] = np.fromiter((int(t) for t in toks), dtype=np.int64, count=len(toks))
    if k + 1 != n:
        raise ValueError(f"{path}: face count mismatch {k+1} != {n}")
    return lens, verts


def _read_label_field(path: Path) -> np.ndarray:
    _, body = _count_and_body(path.read_text(encoding="utf-8"))
    return np.fromstring(body, sep=" ", dtype=np.int64)




def cut_zone(of_dir: Path, r_cut_m: float, zone: str = "impeller") -> dict:
    poly = of_dir / "constant" / "polyMesh"

    pts_txt = (poly / "points").read_text(encoding="utf-8")
    _, pbody = _count_and_body(pts_txt)
    pts = np.fromstring(pbody.replace("(", " ").replace(")", " "), sep=" ").reshape(-1, 3)
    lens, verts = _read_faces(poly / "faces")
    owner = _read_label_field(poly / "owner")
    try:
        neigh = _read_label_field(poly / "neighbour")
    except Exception:                       # pragma: no cover
        neigh = np.zeros(0, dtype=np.int64)

    # face centres
    fcent = np.zeros((len(verts), 3))
    for k, v in enumerate(verts):
        fcent[k] = pts[v].mean(axis=0)

    n_cells = int(max(owner.max(), neigh.max() if neigh.size else -1)) + 1
    cell_sum = np.zeros((n_cells, 3))
    cell_cnt = np.zeros(n_cells, dtype=np.int64)
    for src in (owner, neigh):
        if src.size == 0:
            continue
        # neighbour has n_internal_faces entries, owner has n_faces;
        # both are aligned to the fcent prefix by face index 0..len-1.
        fc = fcent[:src.size]
        cnt = np.bincount(src, minlength=n_cells).astype(np.int64)
        cell_cnt += cnt
        for c in range(3):
            cell_sum[:, c] += np.bincount(src, weights=fc[:, c], minlength=n_cells)
    cc = cell_sum / np.maximum(cell_cnt, 1)[:, None]

    r = np.hypot(cc[:, 0], cc[:, 1])
    keep = np.nonzero(r <= r_cut_m)[0]

    cz = of_dir / "constant" / "polyMesh" / "cellZones"
    txt = cz.read_text(encoding="utf-8")
    labels = []
    for start in range(0, keep.size, 100):
        labels.append(" ".join(str(int(x)) for x in keep[start:start + 100]))
    new_body = (
        "1\n(\n"
        f"    {zone}\n    {{\n"
        "        type cellZone;\n"
        f"        cellLabels {keep.size}\n(\n"
        + "\n".join(labels) + "\n)\n;\n"
        "    }\n)\n"
    )
    # replace only the body; keep the FoamFile header (v2606 requires class=regIOobject)
    head = txt[:txt.index("\n1\n")] if "\n1\n" in txt else txt[:txt.index("1\n(")]
    cz.write_text(head + "\n" + new_body, encoding="utf-8")

    info = {
        "zone": zone,
        "r_cut_m": float(r_cut_m),
        "n_cells_total": int(n_cells),
        "n_cells_kept": int(keep.size),
        "n_cells_stationary": int(n_cells - keep.size),
        "kept_r_max_m": float(r[keep].max()) if keep.size else None,
        "dropped_r_min_m": float(np.setdiff1d(np.arange(n_cells), keep).size and
                                 r[np.setdiff1d(np.arange(n_cells), keep)].min()),
    }
    return info


def main(argv=None) -> int:
    assert_forbidden_clean()
    ap = argparse.ArgumentParser(description="clip the MRF cellZone to r <= r_cut (extension leaves the rotating zone)")
    ap.add_argument("of_dir")
    ap.add_argument("r_cut_mm", type=float)
    ap.add_argument("--zone", default="impeller")
    a = ap.parse_args(argv)

    of_dir = Path(a.of_dir).expanduser().resolve()
    if not (of_dir / "constant" / "polyMesh" / "cellZones").is_file():
        print(f"[ERR] missing {of_dir}/constant/polyMesh/cellZones", file=sys.stderr)
        return 2
    info = cut_zone(of_dir, float(a.r_cut_mm) * 1e-3, a.zone)
    for k, v in info.items():
        print(f"[cellZones] {k} = {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
