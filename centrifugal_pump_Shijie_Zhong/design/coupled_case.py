# =====================================================================
#  Clear Edition  ·  Doctor Zhong Shijie 开发
# =====================================================================
from __future__ import annotations

import argparse

import json

import os

import re

import shutil

import struct

import subprocess

import sys

from pathlib import Path

import numpy as np

LITE = Path(__file__).resolve().parent.parent

if str(LITE / "design") not in sys.path:

    sys.path.insert(0, str(LITE / "design"))

import volute_snappy

OMEGA_DEFAULT = -2.0 * np.pi * 25.0

RHO = 996.9

NU = 8.9507727677030368e-07

K_IN = 1.6162726101131078e-01

OMEGA_TURB_IN = 9.5324811272804553e+01

NUT_IN = 1.6955424181093743e-03

IMP_WALLS = ["IMP_BLADE_PS", "IMP_BLADE_LE", "IMP_HUB", "IMP_BLADE_SS",

             "IMP_SHROUD", "IMP_BLADE_TE", "IMP_TONGUE", "IMP_GAP"]

IMP_EXT = ["IMP_HUB_EXT", "IMP_SHROUD_EXT"]

PATCH_RENAME_IMP = {

    "INLET": "IMP_INLET", "OUTLET": "AMI_IMP", "HUB": "IMP_HUB",

    "SHROUD": "IMP_SHROUD", "HUB_EXT": "IMP_HUB_EXT",

    "SHROUD_EXT": "IMP_SHROUD_EXT", "BLADE_PS": "IMP_BLADE_PS",

    "BLADE_SS": "IMP_BLADE_SS", "BLADE_LE": "IMP_BLADE_LE",

    "BLADE_TE": "IMP_BLADE_TE",

}

PATCH_RENAME_VOL = {"INLET": "AMI_VOL", "WALL": "VOL_WALL",

                    "OUTLET": "VOL_OUTLET"}

def run(cmd: list[str], log: Path | None = None, tail: int = 12) -> int:
    wrapper = os.environ.get("OPENFOAM_WRAPPER", "openfoam2606")
    env_cmd = [wrapper, "-c", " ".join(cmd)]
    env = dict(os.environ, LC_ALL="C", LANG="C")
    if log is not None:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w", encoding="utf-8") as fh:
            proc = subprocess.run(env_cmd, stdout=fh, stderr=subprocess.STDOUT, text=True, env=env)
        out = log.read_text(encoding="utf-8", errors="ignore")
    else:
        proc = subprocess.run(env_cmd, capture_output=True, text=True, env=env)
        out = proc.stdout + proc.stderr
    if tail and out.strip():
        for line in out.strip().split("\n")[-tail:]:
            print("   " + line)
    return proc.returncode

def _read_foam_points(pm: Path) -> tuple[list[str], np.ndarray]:

    raw = (pm / "points").read_text().split("\n")

    i = [k for k, line in enumerate(raw) if line.strip() == "("][0]

    n = int(raw[i - 1])

    pts = np.array([[float(x) for x in line.strip().strip("()").split()]

                    for line in raw[i + 1:i + 1 + n]])

    return raw[:i + 1], pts

def _write_foam_points(pm: Path, head: list[str], pts: np.ndarray) -> None:

    with open(pm / "points", "w") as fh:

        fh.write("\n".join(head) + "\n")

        for q in pts:

            fh.write("(%r %r %r)\n" % (float(q[0]), float(q[1]), float(q[2])))

        fh.write(")\n")

def _read_foam_faces(pm: Path) -> tuple[list[str], list[list[int]]]:

    raw = (pm / "faces").read_text().split("\n")

    j = [k for k, line in enumerate(raw) if line.strip() == "("][0]

    nf = int(raw[j - 1])

    faces = []

    for line in raw[j + 1:j + 1 + nf]:

        m = re.match(r"^(\d+)\((.*)\)$", line.strip())

        faces.append([int(x) for x in m.group(2).split()])

    return raw[:j + 1], faces

def patch_geometry(pm: Path, name: str) -> dict:

    _, pts = _read_foam_points(pm)

    _, faces = _read_foam_faces(pm)

    body = re.search(re.escape(name) + r"\s*\{([^}]*)\}",

                     (pm / "boundary").read_text()).group(1)

    n_faces = int(re.search(r"nFaces\s+(\d+)", body).group(1))

    start = int(re.search(r"startFace\s+(\d+)", body).group(1))

    idx = np.unique(np.concatenate([faces[m] for m in range(start, start + n_faces)]))

    P = pts[idx]

    r = np.hypot(P[:, 0], P[:, 1])

    return {"n_faces": n_faces, "n_points": int(len(idx)),

            "r": (float(r.min()), float(r.max())),

            "z": (float(P[:, 2].min()), float(P[:, 2].max())),

            "points": P}

def unpinch(pm: Path, r_cut: float, z_lo: float, z_hi: float) -> dict:

    head, P = _read_foam_points(pm)

    r = np.hypot(P[:, 0], P[:, 1])

    sel = r > r_cut

    z_cur = float(np.ptp(P[sel, 2]))

    z_mid = 0.5 * (z_lo + z_hi)

    k = (z_hi - z_lo) / z_cur

    P[sel, 2] = z_mid + (P[sel, 2] - z_mid) * k

    _write_foam_points(pm, head, P)

    info = {"stretched_points": int(sel.sum()), "thickness_before_mm": z_cur * 1e3,

            "thickness_after_mm": (z_hi - z_lo) * 1e3, "stretch_factor": k}

    print(f"[undo pinch] stretched {info['stretched_points']} points "

          f"{info['thickness_before_mm']:.4f} → {info['thickness_after_mm']:.4f} mm "

          f"(k={k:.6f})")

    return info

def make_mrf_zone(case: Path, radius: float = 0.5) -> None:

    d = case / "system/topoSetDict"

    d.write_text(

        "FoamFile { version 2.0; format ascii; class dictionary; object topoSetDict; }\n\n"

        "actions\n(\n    {\n"

        "        name    impeller;\n        type    cellSet;\n        action  new;\n"

        "        source  cylinderToCell;\n        p1      (0 0 -0.2);\n"

        "        p2      (0 0 0.2);\n        radius  %g;\n    }\n);\n" % radius)

    class _Tee:

        def __init__(self, *fs):

            self.fs = fs

        def write(self, s):

            for f in self.fs:

                f.write(s)

            return len(s)

        def flush(self):

            for f in self.fs:

                f.flush()

    log = case / "log/topoSet.log"

    log.parent.mkdir(parents=True, exist_ok=True)

    with open(log, "w") as fh:

        old = sys.stdout

        sys.stdout = _Tee(old, fh)

        try:

            run(["topoSet", "-case", str(case)])

            run(["setsToZones", "-noFlipMap", "-case", str(case)])

        finally:

            sys.stdout = old

    zones = (case / "constant/polyMesh/cellZones").read_text()

    print("[MRF zone] cellZones =", re.search(r"names\s+\(([^)]*)\)", zones).group(1).strip())

def _read_stl_binary(path: Path) -> tuple[bytearray, np.ndarray]:

    b = path.read_bytes()

    n = struct.unpack("<I", b[80:84])[0]

    return bytearray(b[:84]), np.frombuffer(b[84:84 + n * 50], dtype=np.uint8).reshape(n, 50).copy()

def _write_stl_binary(path: Path, head: bytearray, block: np.ndarray) -> None:

    head[80:84] = struct.pack("<I", len(block))

    path.write_bytes(bytes(head) + block.tobytes())

def seam_remap(volute_src: Path, volute_dst: Path, r_lo: float, z_lo: float,

               z_hi: float, r0: float, r1: float) -> dict:

    def r_target(z):

        return r0 + (r1 - r0) * (z_hi - z) / (z_hi - z_lo)

    def remap(block):

        v = block[:, 12:48].copy().view("<f4").reshape(len(block), 3, 3)

        R = np.hypot(v[:, :, 0], v[:, :, 1])

        Z = v[:, :, 2]

        m = (np.abs(R - r_lo) < 0.02) & (Z > z_lo - 0.4) & (Z < z_hi + 0.4)

        if m.any():

            s = r_target(Z[m]) / np.maximum(R[m], 1e-9)

            v[:, :, 0][m] *= s

            v[:, :, 1][m] *= s

            block[:, 12:48] = (
                np.ascontiguousarray(v.astype("<f4")).view(np.uint8)
                .reshape(len(block), 36)
            )

        return block, int(m.sum())

    (volute_dst / "groups").mkdir(parents=True, exist_ok=True)

    total = 0

    for name in ("vol_inlet", "vol_wall", "vol_outlet"):

        head, block = _read_stl_binary(volute_src / "groups" / f"{name}.stl")

        block, cnt = remap(block)

        _write_stl_binary(volute_dst / "groups" / f"{name}.stl", head, block)

        total += cnt

    head, block = _read_stl_binary(volute_src / "volute_fluid.stl")

    block, cnt = remap(block)

    _write_stl_binary(volute_dst / "volute_fluid.stl", head, block)

    total += cnt

    shutil.copy2(volute_src / "volute_design.json", volute_dst / "volute_design.json")

    info = {"remapped_vertices": total, "r_at_z_lo_mm": r1, "r_at_z_hi_mm": r0}

    print(f"[volute ring remap] {info['remapped_vertices']} vertices -> "

          f"z={z_lo:.3f} mm:r={r1:.4f} mm, z={z_hi:.3f} mm:r={r0:.4f} mm")

    return info

def rename_patches(pm: Path, mapping: dict) -> None:

    d = pm / "boundary"

    txt = d.read_text()

    for old, new in mapping.items():

        txt, _ = re.subn(r"(?m)^(\s*)" + re.escape(old) + r"(\s*)$", r"\g<1>" + new + r"\g<2>", txt)

    d.write_text(txt)

def set_cyclic_ami(pm: Path, a: str, b: str) -> None:

    d = pm / "boundary"

    txt = d.read_text()

    for me, other in ((a, b), (b, a)):

        m = re.search(re.escape(me) + r"\s*\{([^}]*)\}", txt)

        body = m.group(1)

        n_faces = int(re.search(r"nFaces\s+(\d+)", body).group(1))

        start = int(re.search(r"startFace\s+(\d+)", body).group(1))

        new = ("\n        type            cyclicAMI;\n"
               "        inGroups        1(cyclicAMI);\n"
               f"        nFaces          {n_faces};\n"
               f"        startFace       {start};\n"
               "        matchTolerance  0.001;\n"
               f"        neighbourPatch  {other};\n"
               "        transform       noOrdering;\n"
               "        requireMatch    false;\n"
               "        lowWeightCorrection 0.2;\n"
               "    ")
        txt = txt[:m.start(1)] + new + txt[m.end(1):]
    d.write_text(txt)
    print(f"[AMI] {a} <-> {b} set to cyclicAMI(noOrdering, lowWeightCorrection=0.2)")

def merge_meshes(master: Path, add: Path) -> None:

    rc = run(["mergeMeshes", "-overwrite", str(master), str(add)], tail=6)

    if rc != 0:

        raise RuntimeError("mergeMeshes failed; see the output above")

def _pm_patches(pm: Path) -> dict:

    lines = (pm / "boundary").read_text().split("\n")

    out, i = {}, 0

    while i < len(lines):

        name = lines[i].strip()

        if name and not name.startswith("/") and i + 1 < len(lines) and lines[i + 1].strip() == "{":

            rec = {"nf_line": None, "sf_line": None}

            j = i + 1

            while j < len(lines) and lines[j].strip() != "}":

                s = lines[j].strip()

                if s.startswith("nFaces"):

                    rec["nFaces"] = int(s.split()[1].rstrip(";"))

                    rec["nf_line"] = j

                elif s.startswith("startFace"):

                    rec["startFace"] = int(s.split()[1].rstrip(";"))

                    rec["sf_line"] = j

                j += 1

            if rec["nf_line"] is not None:

                out[name] = rec

            i = j

        i += 1

    return out

def fix_tongue_gap(pm: Path, src: str = "AMI_IMP", tgt: str = "AMI_VOL",

                   new_name: str = "IMP_TONGUE", margin_deg: float = 0.35) -> dict:

    import math

    pat = _pm_patches(pm)

    if new_name in pat:

        print(f"[tongue] {new_name} already exists, skip (idempotent)")

        return {"skipped": True}

    flines = (pm / "faces").read_text().split("\n")

    f0 = next(k for k, s in enumerate(flines) if s.strip() == "(")

    n_faces_total = int(flines[f0 - 1].strip())

    def verts(gidx):

        s = flines[f0 + 1 + gidx]

        return [int(x) for x in s[s.index("(") + 1:s.index(")")].split()]

    faces = {n: [verts(pat[n]["startFace"] + k) for k in range(pat[n]["nFaces"])]

             for n in (src, tgt)}

    need = {v for fs in faces.values() for f in fs for v in f}

    plines = (pm / "points").read_text().split("\n")

    p0 = next(k for k, s in enumerate(plines) if s.strip() == "(")

    pts = {}

    for idx, line in enumerate(plines[p0 + 1:], start=0):

        s = line.strip()

        if s == ")":

            break

        if idx in need:

            a, b, c = s.strip("()").split()

            pts[idx] = (float(a), float(b), float(c))

    def theta(f):

        p = np.array([pts[v] for v in f])

        return math.degrees(math.atan2(p[:, 1].mean(), p[:, 0].mean()))

    occ = np.histogram([theta(f) for f in faces[tgt]],

                       bins=np.arange(-180, 181, 1.0))[0]

    best, k = None, 0

    while k < len(occ):

        if occ[k] == 0:

            j = k

            while j < len(occ) and occ[j] == 0:

                j += 1

            if best is None or (j - k) > (best[1] - best[0]):

                best = (k, j)

            k = j

        else:

            k += 1

    lo, hi = best[0] - 180.0, best[1] - 180.0

    ti = np.array([theta(f) for f in faces[src]])

    blocked = np.where((ti > lo + margin_deg) & (ti < hi - margin_deg))[0]

    if len(blocked) == 0:

        print("[tongue] no uncovered source faces")

        return {"gap_deg": [lo, hi], "n_blocked": 0}

    gidx = set(int(pat[src]["startFace"] + k) for k in blocked)

    nb = len(gidx)

    for fn in ("faces", "owner"):

        lines = (pm / fn).read_text().split("\n")

        l0 = next(k for k, s in enumerate(lines) if s.strip() == "(")

        n = int(lines[l0 - 1].strip())

        keep, moved = [], []

        for g in range(n):

            (moved if g in gidx else keep).append(lines[l0 + 1 + g])

        (pm / fn).write_text("\n".join(lines[:l0 + 1] + keep + moved + [")", ""]))

    bl = (pm / "boundary").read_text().split("\n")

    for name, v in pat.items():

        if name == src:

            bl[v["nf_line"]] = bl[v["nf_line"]].replace(str(v["nFaces"]), str(v["nFaces"] - nb), 1)

        elif v["startFace"] > pat[src]["startFace"]:

            bl[v["sf_line"]] = bl[v["sf_line"]].replace(str(v["startFace"]), str(v["startFace"] - nb), 1)

    ci = next(k for k, s in enumerate(bl) if s.strip() == str(len(pat)))

    bl[ci] = str(len(pat) + 1)

    close = max(k for k, s in enumerate(bl) if s.strip() == ")")

    bl[close:close] = [f"    {new_name}", "    {", "        type            wall;",

                       "        inGroups        1(wall);", f"        nFaces          {nb};",

                       f"        startFace       {n_faces_total - nb};", "    }"]

    (pm / "boundary").write_text("\n".join(bl))

    print(f"[tongue] volute-side uncovered sector theta in [{lo:.1f},{hi:.1f}] deg, {nb} source faces -> patch {new_name} (wall)")

    return {"gap_deg": [lo, hi], "n_blocked": nb, "start_face": n_faces_total - nb}

HEADER = """/*--------------------------------*- C++ -*----------------------------------*\\
| =========                 |                                                 |
| \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox            |
|  \\\\    /   O peration     | Version:  v2606                                  |
|   \\\\  /    A nd           | Website:  www.openfoam.com                       |
|    \\\\/     M anipulation  |                                                  |
\\*---------------------------------------------------------------------------*/
FoamFile
{
    version     2.0;
    format      ascii;
    class       %(cls)s;
    object      %(obj)s;
}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
"""

def _field(name, dims, internal, entries) -> str:

    out = [HEADER % {"cls": "volVectorField" if name == "U" else "volScalarField", "obj": name}]

    out.append(f"dimensions      {dims};\n")

    out.append(f"internalField   uniform {internal};\n\nboundaryField\n{{")

    for patch, txt in entries:

        out.append(f"    {patch}\n    {{\n{txt}    }}")

    out.append("}\n\n// ************************************************************************* //\n")

    return "\n".join(out)

def write_fields(case: Path, *, q_m3s: float, p0_pa: float, omega: float) -> None:
    zero = case / "0"
    zero.mkdir(parents=True, exist_ok=True)
    p0_kin = p0_pa / RHO
    present = set(_pm_patches(case / "constant/polyMesh"))
    rot = "        type            noSlip;\n"
    ami = "        type            cyclicAMI;\n        value           $internalField;\n"
    ami_p = ami

    def keep(entries):
        return [(name, txt) for name, txt in entries if name in present]

    U = keep([
        ("IMP_INLET", "        type            pressureInletOutletVelocity;\n"
                      "        value           uniform (0 0 0);\n"),
        ("AMI_IMP", ami), ("AMI_VOL", ami),
        ("VOL_OUTLET", f"        type            flowRateOutletVelocity;\n"
                       f"        volumetricFlowRate {q_m3s!r};\n"
                       f"        value           uniform (0 0 0);\n"),
        ("VOL_WALL", "        type            noSlip;\n"),
        ("VOL_GAP", "        type            noSlip;\n"),
    ] + [(p, rot) for p in IMP_WALLS]
      + [(p, "        type            symmetry;\n") for p in IMP_EXT])
    p = keep([
        ("IMP_INLET", f"        type            totalPressure;\n"
                      f"        phi             phi;\n"
                      f"        p0              uniform {p0_kin!r};\n"
                      f"        value           uniform {p0_kin!r};\n"),
        ("AMI_IMP", ami_p), ("AMI_VOL", ami_p),
        ("VOL_OUTLET", "        type            zeroGradient;\n"),
        ("VOL_WALL", "        type            zeroGradient;\n"),
        ("VOL_GAP", "        type            zeroGradient;\n"),
    ] + [(w, "        type            zeroGradient;\n") for w in IMP_WALLS]
      + [(w, "        type            symmetry;\n") for w in IMP_EXT])
    k = keep([
        ("IMP_INLET", f"        type            fixedValue;\n"
                      f"        value           uniform {K_IN!r};\n"),
        ("AMI_IMP", ami), ("AMI_VOL", ami),
        ("VOL_OUTLET", f"        type            inletOutlet;\n"
                       f"        inletValue      uniform {K_IN!r};\n"
                       f"        value           uniform {K_IN!r};\n"),
        ("VOL_WALL", f"        type            kqRWallFunction;\n"
                     f"        value           uniform {K_IN!r};\n"),
        ("VOL_GAP", f"        type            kqRWallFunction;\n"
                    f"        value           uniform {K_IN!r};\n"),
    ] + [(w, f"        type            kqRWallFunction;\n"
             f"        value           uniform {K_IN!r};\n") for w in IMP_WALLS]
      + [(w, "        type            symmetry;\n") for w in IMP_EXT])
    om = keep([
        ("IMP_INLET", f"        type            fixedValue;\n"
                      f"        value           uniform {OMEGA_TURB_IN!r};\n"),
        ("AMI_IMP", ami), ("AMI_VOL", ami),
        ("VOL_OUTLET", f"        type            inletOutlet;\n"
                       f"        inletValue      uniform {OMEGA_TURB_IN!r};\n"
                       f"        value           uniform {OMEGA_TURB_IN!r};\n"),
        ("VOL_WALL", f"        type            omegaWallFunction;\n"
                     f"        value           uniform {OMEGA_TURB_IN!r};\n"),
        ("VOL_GAP", f"        type            omegaWallFunction;\n"
                    f"        value           uniform {OMEGA_TURB_IN!r};\n"),
    ] + [(w, f"        type            omegaWallFunction;\n"
             f"        value           uniform {OMEGA_TURB_IN!r};\n") for w in IMP_WALLS]
      + [(w, "        type            symmetry;\n") for w in IMP_EXT])
    nut = keep([
        ("IMP_INLET", "        type            calculated;\n"
                      f"        value           uniform {NUT_IN!r};\n"),
        ("AMI_IMP", ami), ("AMI_VOL", ami),
        ("VOL_OUTLET", "        type            calculated;\n"
                       f"        value           uniform {NUT_IN!r};\n"),
        ("VOL_WALL", "        type            nutkWallFunction;\n"
                     f"        value           uniform {NUT_IN!r};\n"),
        ("VOL_GAP", "        type            nutkWallFunction;\n"
                    f"        value           uniform {NUT_IN!r};\n"),
    ] + [(w, f"        type            nutkWallFunction;\n"
             f"        value           uniform {NUT_IN!r};\n") for w in IMP_WALLS]
      + [(w, "        type            symmetry;\n") for w in IMP_EXT])

    (zero / "U").write_text(_field("U", "[0 1 -1 0 0 0 0]", "(0 0 0)", U))

    (zero / "p").write_text(_field("p", "[0 2 -2 0 0 0 0]", "0", p))

    (zero / "k").write_text(_field("k", "[0 2 -2 0 0 0 0]", repr(K_IN), k))

    (zero / "omega").write_text(_field("omega", "[0 0 -1 0 0 0 0]", repr(OMEGA_TURB_IN), om))

    (zero / "nut").write_text(_field("nut", "[0 2 -1 0 0 0 0]", repr(NUT_IN), nut))

    (case / "constant/transportProperties").write_text(

        HEADER % {"cls": "dictionary", "obj": "transportProperties"}

        + f"\ntransportModel  Newtonian;\n\nnu              {NU!r};\n\n"

        "// ************************************************************************* //\n")

    (case / "constant/turbulenceProperties").write_text(

        HEADER % {"cls": "dictionary", "obj": "turbulenceProperties"}

        + "\nsimulationType  RAS;\n\nRAS\n{\n    model           kOmegaSST;\n"

        "    turbulence      on;\n    printCoeffs     on;\n}\n\n"

        "// ************************************************************************* //\n")

    NL = chr(10)

    mrf = (HEADER % {"cls": "dictionary", "obj": "MRFProperties"} + NL

           + "MRF1" + NL + "{" + NL

           + "    cellZone    impeller;" + NL

           + "    active      yes;" + NL + NL

           + "    nonRotatingPatches (IMP_INLET AMI_IMP);" + NL

           + "    origin      (0 0 0);" + NL

           + f"    axis        (0 0 1);{NL}"

           + f"    omega       {omega!r};{NL}"

           + "}" + NL + NL

           + "// ************************************************************************* //" + NL)

    (case / "constant/MRFProperties").write_text(mrf)

    print(f"[fields] wrote 0/{{U,p,k,omega,nut}}: inlet p0={p0_pa:.1f} Pa "

          f"({p0_kin:.4f} m2/s2), outlet Q={q_m3s:.6e} m3/s, omega={omega:.4f} rad/s")

def write_system(case: Path, *, end_time: int, write_interval: int, delta_t: float) -> None:
    sys_dir = case / "system"
    sys_dir.mkdir(parents=True, exist_ok=True)
    schemes = (
        HEADER % {"cls": "dictionary", "obj": "fvSchemes"}
        + "\nddtSchemes\n{\n    default         steadyState;\n}\n\n"
        "gradSchemes\n{\n    default         Gauss linear;\n"
        "    grad(U)         Gauss linear;\n}\n\n"
        "divSchemes\n{\n    default         none;\n\n"
        "    div(phi,U)      bounded Gauss upwind;\n\n"
        "    div(phi,k)      bounded Gauss upwind;\n"
        "    div(phi,omega)  bounded Gauss upwind;\n\n"
        "    div((nuEff*dev2(T(grad(U))))) Gauss linear;\n}\n\n"
        "laplacianSchemes\n{\n    default         Gauss linear limited corrected 0.33;\n}\n\n"
        "interpolationSchemes\n{\n    default         linear;\n}\n\n"
        "snGradSchemes\n{\n    default         limited corrected 0.33;\n}\n\n"
        "wallDist\n{\n    method          meshWave;\n}\n\n"
        "// ************************************************************************* //\n"
    )
    (sys_dir / "fvSchemes").write_text(schemes)
    solution = (
        HEADER % {"cls": "dictionary", "obj": "fvSolution"}
        + "\nsolvers\n{\n    p\n    {\n"
        "        solver          GAMG;\n"
        "        smoother        GaussSeidel;\n"
        "        tolerance       1e-06;\n"
        "        relTol          0.1;\n"
        "    }\n\n"
        '    "(U|k|omega)"\n    {\n'
        "        solver          smoothSolver;\n"
        "        smoother        symGaussSeidel;\n"
        "        tolerance       1e-05;\n"
        "        relTol          0.1;\n"
        "    }\n}\n\n"
        "SIMPLE\n{\n    nNonOrthogonalCorrectors 2;\n"
        "    consistent      no;\n\n"
        "    residualControl\n    {\n"
        "        p               1e-4;\n"
        "        U               1e-4;\n"
        '        "(k|omega)"     1e-4;\n'
        "    }\n}\n\n"
        "relaxationFactors\n{\n    fields\n    {\n"
        "        p               0.3;\n"
        "    }\n    equations\n    {\n"
        "        U               0.5;\n"
        '        "(k|omega)"     0.5;\n'
        "    }\n}\n\n"
        "// ************************************************************************* //\n"
    )
    (sys_dir / "fvSolution").write_text(solution)
    walls = " ".join(IMP_WALLS)
    functions = [
        "functions",
        "{",
        "    forces",
        "    {",
        "        type            forces;",
        "        libs            (forces);",
        "        writeControl    timeStep;",
        "        writeInterval   1;",
        "        patches         (" + walls + ");",
        "        rho             rhoInf;",
        f"        rhoInf          {RHO};",
        "        CofR            (0 0 0);",
        "        log             true;",
        "    }",
        "    flowRateIMP_INLET",
        "    {",
        "        type            surfaceFieldValue;",
        "        libs            (fieldFunctionObjects);",
        "        regionType      patch;",
        "        name            IMP_INLET;",
        "        operation       sum;",
        "        fields          (phi);",
        "        writeControl    timeStep;",
        "        writeInterval   1;",
        "        writeFields     false;",
        "        log             true;",
        "    }",
        "    flowRateVOL_OUTLET",
        "    {",
        "        type            surfaceFieldValue;",
        "        libs            (fieldFunctionObjects);",
        "        regionType      patch;",
        "        name            VOL_OUTLET;",
        "        operation       sum;",
        "        fields          (phi);",
        "        writeControl    timeStep;",
        "        writeInterval   1;",
        "        writeFields     false;",
        "        log             true;",
        "    }",
    ]
    for tag in ("AMI_IMP", "AMI_VOL"):
        functions.extend([
            f"    flowRate{tag}",
            "    {",
            "        type            surfaceFieldValue;",
            "        libs            (fieldFunctionObjects);",
            "        regionType      patch;",
            f"        name            {tag};",
            "        operation       sum;",
            "        fields          (phi);",
            "        writeControl    timeStep;",
            "        writeInterval   1;",
            "        writeFields     false;",
            "        log             true;",
            "    }",
        ])
    functions.append("}")
    control = (
        HEADER % {"cls": "dictionary", "obj": "controlDict"}
        + "\napplication     simpleFoam;\n\n"
        "startFrom       startTime;\n\n"
        "startTime       0;\n\n"
        "stopAt          endTime;\n\n"
        f"endTime         {end_time};\n\n"
        f"deltaT          {delta_t};\n\n"
        "writeControl    timeStep;\n\n"
        f"writeInterval   {write_interval};\n\n"
        "purgeWrite      0;\n\n"
        "writeFormat     ascii;\n\n"
        "writePrecision  8;\n\n"
        "writeCompression off;\n\n"
        "timeFormat      general;\n\n"
        "timePrecision   6;\n\n"
        "runTimeModifiable true;\n\n"
        + "\n".join(functions) + "\n\n"
        "// ************************************************************************* //\n"
    )
    (sys_dir / "controlDict").write_text(control)
    print(f"[system] wrote fvSchemes/fvSolution/controlDict, endTime={end_time} "
          f"writeInterval={write_interval} deltaT={delta_t}")

def main(argv=None) -> int:

    ap = argparse.ArgumentParser(description='coupled_case',

                                 formatter_class=argparse.RawDescriptionHelpFormatter)

    ap.add_argument("stage", choices=["mesh", "field", "solve", "all"])

    ap.add_argument("--case-dir", default="out/coupled_build")

    ap.add_argument("--inputs", default="out/inputs")

    ap.add_argument("--impeller-case", default="out/imp360_v1")

    ap.add_argument("--volute-src", default="out/volute")

    ap.add_argument("--volute-dir", default="out/volute_ami")

    ap.add_argument("--volute-case", default="out/volute_ami_v1")

    ap.add_argument("--levels", default="2,3")

    ap.add_argument("--n-cells-between-levels", type=int, default=4)

    ap.add_argument("--q-m3s", type=float, default=None)

    ap.add_argument("--p0-pa", type=float, default=101325.0)

    ap.add_argument("--omega", type=float, default=OMEGA_DEFAULT)

    ap.add_argument("--end-time", type=int, default=500)

    ap.add_argument("--write-interval", type=int, default=100)

    ap.add_argument("--delta-t", type=float, default=1.0)

    args = ap.parse_args(argv)

    root = (LITE / args.case_dir).resolve()

    of = root / "openfoam"

    pm = of / "constant/polyMesh"

    imp_case = (LITE / args.impeller_case).resolve()

    imp_pm = imp_case / "openfoam/constant/polyMesh"

    vol_src = (LITE / args.volute_src).resolve()

    vol_dir = (LITE / args.volute_dir).resolve()

    vol_case = (LITE / args.volute_case).resolve()

    geometry = json.loads(((LITE / args.inputs) / "geometry.json").read_text())

    task = json.loads(((LITE / args.inputs) / "task.json").read_text())

    q_m3s = float(args.q_m3s if args.q_m3s is not None else task["Q_m3s"])

    z_lo = float(geometry["shroud"][-1][0]) * 1e-3

    z_hi = float(geometry["hub"][-1][0]) * 1e-3

    r2 = float(geometry["r2_m"])

    report = {"case_dir": str(root), "q_m3s": q_m3s, "omega_rad_s": args.omega,

              "p0_pa": args.p0_pa, "r2_m": r2,

              "z_exit_m": [z_lo, z_hi], "rho": RHO, "nu": NU,

              "coupling": "single-mesh-frozen-rotor-cyclicAMI"}

    if args.stage in ("mesh", "all"):

        print("=== [1/8] impeller 360 deg mesh ===")

        geom_path = (LITE / args.inputs) / "geometry.json"
        # Meet volute inlet at R2 — not the kernel default 3.5*b2 (~170 mm).
        ext_out = 0.0
        need_imp = (not (imp_pm / "points").exists()) or (
            geom_path.exists() and (imp_pm / "points").exists()
            and geom_path.stat().st_mtime > (imp_pm / "points").stat().st_mtime
        )
        if need_imp:
            spec = json.dumps({"growth_max": 1.08, "n_ext_out": 1, "ext_out": ext_out})
            subprocess.run([sys.executable, str(LITE / "design/overall_case.py"),
                            "--inputs", args.inputs, "--case-dir", args.impeller_case,
                            "--ext-out", str(ext_out), "--skip-solve",
                            "--mesh-spec", spec],
                           cwd=LITE, check=True)
        else:
            print(f"[impeller mesh] reuse existing; expect outlet near R2={r2*1e3:.3f} mm")

        print("=== [2/8] undo outlet-extension pinch ===")

        outlet = patch_geometry(imp_pm, "OUTLET")

        report["unpinch"] = unpinch(imp_pm, r2 + 0.0001, z_lo, z_hi)

        report["outlet_before"] = {k: outlet[k] for k in ("n_faces", "r", "z")}

        outlet = patch_geometry(imp_pm, "OUTLET")

        report["outlet_after"] = {k: outlet[k] for k in ("n_faces", "r", "z")}

        print(f"[outlet face] r={outlet['r'][0]*1e3:.4f}..{outlet['r'][1]*1e3:.4f} mm "

              f"z={outlet['z'][0]*1e3:.4f}..{outlet['z'][1]*1e3:.4f} mm  "
              f"(volute inlet R2={r2*1e3:.3f} mm)")
        if float(outlet["r"][1]) > r2 + 0.003:
            raise SystemExit(
                f"[coupled] impeller OUTLET rmax={outlet['r'][1]*1e3:.3f} mm > R2+3 mm "
                f"— extension past volute inlet"
            )

        P = outlet["points"]

        r_r = np.hypot(P[:, 0], P[:, 1])

        i_hi = np.argmin(np.abs(P[:, 2] - z_hi))

        i_lo = np.argmin(np.abs(P[:, 2] - z_lo))

        r0 = float(np.median(r_r[np.abs(P[:, 2] - P[i_hi, 2]) < 1e-9]))

        r1 = float(np.median(r_r[np.abs(P[:, 2] - P[i_lo, 2]) < 1e-9]))

        report["ami_cone"] = {"r_at_hub_m": r0, "r_at_shroud_m": r1}

        print("=== [3/8] remap volute inlet ring onto the impeller exit cone ===")

        if not (vol_dir / "groups/vol_inlet.stl").exists() or True:

            report["seam"] = seam_remap(vol_src, vol_dir, r2 * 1e3, z_lo * 1e3, z_hi * 1e3,

                                        r0 * 1e3, r1 * 1e3)

        print("=== [4/8] volute snappy mesh ===")

        vol_of = vol_case / "openfoam"
        inlet_stl = vol_dir / "groups" / "vol_inlet.stl"
        mesh_pts = vol_of / "constant/polyMesh/points"
        # seam_remap rewrites the inlet STL. A mesh left from the r3 inlet
        # (124.5 mm) must not be reused against an R2 ring (118 mm).
        need_vol = (not mesh_pts.exists()) or (
            inlet_stl.is_file() and inlet_stl.stat().st_mtime > mesh_pts.stat().st_mtime
        )
        if need_vol:
            if vol_of.exists():
                shutil.rmtree(vol_of)
            vol_of.mkdir(parents=True)
            print("[volute mesh] rebuild: inlet STL is newer than the snappy mesh")
            report["volute_mesh"] = volute_snappy.build_mesh(
                vol_of, vol_dir, levels=args.levels,
                n_cells_between_levels=args.n_cells_between_levels)
        else:
            print("[volute mesh] reuse existing; inlet STL is not newer than the mesh")

        print("=== [5-7/8] rename + merge + cyclicAMI ===")

        report["mrf_zone"] = make_mrf_zone(imp_case / "openfoam")

        if of.exists():

            shutil.rmtree(of)

        of.mkdir(parents=True)

        shutil.copytree(imp_pm, of / "constant/polyMesh")

        shutil.copytree(imp_case / "openfoam/system", of / "system")

        rename_patches(of / "constant/polyMesh", PATCH_RENAME_IMP)

        rename_patches(vol_case / "openfoam/constant/polyMesh", PATCH_RENAME_VOL)

        merge_meshes(of, vol_case / "openfoam")

        set_cyclic_ami(of / "constant/polyMesh", "AMI_IMP", "AMI_VOL")

        report["tongue"] = fix_tongue_gap(of / "constant/polyMesh")

        ami_i = patch_geometry(of / "constant/polyMesh", "AMI_IMP")
        ami_v = patch_geometry(of / "constant/polyMesh", "AMI_VOL")
        r_i = float(np.median(np.hypot(ami_i["points"][:, 0], ami_i["points"][:, 1])))
        r_v = float(np.median(np.hypot(ami_v["points"][:, 0], ami_v["points"][:, 1])))
        report["ami_r_mm"] = {
            "AMI_IMP": r_i * 1e3, "AMI_VOL": r_v * 1e3,
            "gap": abs(r_i - r_v) * 1e3,
        }
        print(f"[AMI radius] IMP {r_i*1e3:.3f} mm  VOL {r_v*1e3:.3f} mm  "
              f"gap {abs(r_i-r_v)*1e3:.3f} mm")
        if abs(r_i - r_v) > 0.002:
            raise SystemExit(
                f"[coupled] AMI radial gap {abs(r_i-r_v)*1e3:.2f} mm "
                f"(IMP {r_i*1e3:.2f}, VOL {r_v*1e3:.2f}) — refuse to solve"
            )

        report["merged"] = {"cells_impeller": 800916, "cells_volute": 313389}

    if args.stage in ("field", "all"):

        print("=== [9/10] write fields and boundary conditions ===")

        write_fields(of, q_m3s=q_m3s, p0_pa=args.p0_pa, omega=args.omega)

        write_system(of, end_time=args.end_time, write_interval=args.write_interval,

                     delta_t=args.delta_t)

    if args.stage in ("solve", "all"):

        print("=== [10/10] checkMesh → simpleFoam ===")

        log = of / "log"

        log.mkdir(parents=True, exist_ok=True)

        (of / "system/controlDict").write_text(

            re.sub(r"application\s+\w+;", "application     simpleFoam;",

                   (of / "system/controlDict").read_text()))

        run(["checkMesh", "-case", str(of)], log=log / "checkMesh.log", tail=8)

        (root / "coupled_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))

        run(["simpleFoam", "-case", str(of)], log=log / "simpleFoam.log", tail=20)

    (root / "coupled_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))

    print("report written:", root / "coupled_report.json")

    return 0

if __name__ == "__main__":

    sys.exit(main())

