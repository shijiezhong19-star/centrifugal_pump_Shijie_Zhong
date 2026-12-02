# =====================================================================
#  Clear Edition  ·  Doctor Zhong Shijie 开发
# =====================================================================
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

LITE = Path(__file__).resolve().parents[1]
RHO = 996.9
NU = 8.9507727677030368e-07
PSAT = 2300.0
SIGMA = 0.07
RHO_VAP = 0.02308
NU_VAP = 4.273e-04
N_BUBBLE = 1.0e13
D_NUC = 2.0e-06
P0_DEFAULT = 101325.0
WALLS = [
    "IMP_BLADE_PS", "IMP_BLADE_LE", "IMP_HUB", "IMP_BLADE_SS",
    "IMP_SHROUD", "IMP_BLADE_TE", "IMP_TONGUE", "IMP_GAP", "VOL_WALL", "VOL_GAP",
]
EXT = ["IMP_HUB_EXT", "IMP_SHROUD_EXT"]
AMI = ["AMI_IMP", "AMI_VOL"]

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


def run(cmd: list[str], log: Path | None = None, tail: int = 12) -> int:
    wrapper = os.environ.get("OPENFOAM_WRAPPER", "openfoam2606")
    env = dict(os.environ, LC_ALL="C", LANG="C")
    env_cmd = [wrapper, "-c", " ".join(cmd)]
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


def _pm_patches(pm: Path) -> list[str]:
    text = (pm / "boundary").read_text()
    return re.findall(r"^\s{4}([A-Za-z0-9_]+)\n\s+\{", text, re.M)


def read_scalar_internal(path: Path) -> tuple[int, list[float]]:
    txt = path.read_text()
    m = re.search(
        r"internalField\s+nonuniform\s+List<scalar>\s*\n\s*(\d+)\s*\n\(\n(.*?)\n\)\s*;",
        txt,
        re.S,
    )
    if not m:
        m = re.search(
            r"internalField\s+nonuniform\s+List<scalar>\s+(\d+)\s*\(\s*(.*?)\s*\)\s*;",
            txt,
            re.S,
        )
    if not m:
        raise SystemExit(f"cannot parse internalField in {path}")
    n = int(m.group(1))
    vals = [float(x) for x in m.group(2).split()]
    if len(vals) != n:
        raise SystemExit(f"count mismatch in {path}: {len(vals)} vs {n}")
    return n, vals


def _keep(present: set[str], entries: list[tuple[str, str]]) -> list[tuple[str, str]]:
    return [(name, txt) for name, txt in entries if name in present]


def _write_field(path: Path, name: str, dims: str, body_internal: str, entries: list[tuple[str, str]]) -> None:
    lines = [
        HEADER % {"cls": "volScalarField", "obj": name},
        f"dimensions      {dims};",
        "",
        body_internal.rstrip(),
        "",
        "boundaryField",
        "{",
    ]
    for patch, txt in entries:
        lines.append(f"    {patch}")
        lines.append("    {")
        lines.append(txt.rstrip("\n"))
        lines.append("    }")
    lines.append("}")
    lines.append("")
    lines.append("// ************************************************************************* //")
    path.write_text("\n".join(lines) + "\n")


def write_transport(case: Path) -> None:
    text = (
        HEADER % {"cls": "dictionary", "obj": "transportProperties"}
        + "\nphases          (water vapour);\n\n"
        + "phaseChangeTwoPhaseMixture SchnerrSauer;\n\n"
        + f"pSat            {PSAT:g};\n\n"
        + f"sigma           {SIGMA:g};\n\n"
        + "water\n{\n"
        + "    transportModel  Newtonian;\n"
        + f"    nu              {NU!r};\n"
        + f"    rho             {RHO:g};\n"
        + "}\n\n"
        + "vapour\n{\n"
        + "    transportModel  Newtonian;\n"
        + f"    nu              {NU_VAP!r};\n"
        + f"    rho             {RHO_VAP:g};\n"
        + "}\n\n"
        + "SchnerrSauerCoeffs\n{\n"
        + f"    n               {N_BUBBLE:g};\n"
        + f"    dNuc            {D_NUC:g};\n"
        + "    Cc              1;\n"
        + "    Cv              1;\n"
        + "}\n\n"
        + "// ************************************************************************* //\n"
    )
    (case / "constant/transportProperties").write_text(text)


def write_g(case: Path) -> None:
    text = (
        HEADER % {"cls": "uniformDimensionedVectorField", "obj": "g"}
        + "\ndimensions      [0 1 -2 0 0 0 0];\n"
        + "value           (0 0 0);\n\n"
        + "// ************************************************************************* //\n"
    )
    (case / "constant/g").write_text(text)


def write_p_rgh(dst: Path, src_p: Path, present: set[str], p0_pa: float) -> None:
    n, vals = read_scalar_internal(src_p)
    body = "internalField   nonuniform List<scalar>\n%d\n(\n" % n
    body += "\n".join("%.10g" % (v * RHO) for v in vals)
    body += "\n)\n;"
    ami = "        type            cyclicAMI;\n        value           uniform 0;\n"
    ff = "        type            fixedFluxPressure;\n        value           uniform 0;\n"
    entries = _keep(present, [
        ("IMP_INLET",
         "        type            totalPressure;\n"
         "        phi             phi;\n"
         "        rho             rho;\n"
         f"        p0              uniform {p0_pa:g};\n"
         f"        value           uniform {p0_pa:g};\n"),
        ("VOL_OUTLET", "        type            zeroGradient;\n"),
    ] + [(p, ami) for p in AMI]
      + [(w, ff) for w in WALLS]
      + [(e, "        type            symmetry;\n") for e in EXT])
    _write_field(dst, "p_rgh", "[1 -1 -2 0 0 0 0]", body, entries)


def write_alpha(dst: Path, present: set[str]) -> None:
    ami = "        type            cyclicAMI;\n        value           uniform 1;\n"
    zg = "        type            zeroGradient;\n"
    entries = _keep(present, [
        ("IMP_INLET", "        type            fixedValue;\n        value           uniform 1;\n"),
        ("VOL_OUTLET",
         "        type            inletOutlet;\n"
         "        inletValue      uniform 1;\n"
         "        value           uniform 1;\n"),
    ] + [(p, ami) for p in AMI]
      + [(w, zg) for w in WALLS]
      + [(e, "        type            symmetry;\n") for e in EXT])
    _write_field(dst, "alpha.water", "[0 0 0 0 0 0 0]", "internalField   uniform 1;", entries)


def write_system(case: Path, *, start: int, steps: int, write_interval: int, nprocs: int) -> None:
    sys_dir = case / "system"
    sys_dir.mkdir(parents=True, exist_ok=True)
    end = start + steps
    walls = " ".join(w for w in [
        "IMP_BLADE_PS", "IMP_BLADE_SS", "IMP_BLADE_LE", "IMP_BLADE_TE",
        "IMP_HUB", "IMP_SHROUD", "IMP_TONGUE", "IMP_GAP",
    ] if w in set(_pm_patches(case / "constant/polyMesh")))
    schemes = (
        HEADER % {"cls": "dictionary", "obj": "fvSchemes"}
        + "\nddtSchemes\n{\n    default         localEuler;\n}\n\n"
        + "gradSchemes\n{\n    default         Gauss linear;\n    grad(U)         Gauss linear;\n}\n\n"
        + "divSchemes\n{\n    default         none;\n\n"
        + "    div(rhoPhi,U)   Gauss linearUpwind grad(U);\n"
        + "    div(phi,U)      Gauss linearUpwind grad(U);\n\n"
        + "    div(phi,alpha)  Gauss vanLeer;\n"
        + "    div(phirb,alpha) Gauss linear;\n\n"
        + "    div(phi,k)      Gauss upwind;\n"
        + "    div(phi,omega)  Gauss upwind;\n\n"
        + "    div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear;\n}\n\n"
        + "laplacianSchemes\n{\n    default         Gauss linear limited corrected 0.33;\n}\n\n"
        + "interpolationSchemes\n{\n    default         linear;\n}\n\n"
        + "snGradSchemes\n{\n    default         limited corrected 0.33;\n}\n\n"
        + "wallDist\n{\n    method          meshWave;\n}\n\n"
        + "// ************************************************************************* //\n"
    )
    solution = (
        HEADER % {"cls": "dictionary", "obj": "fvSolution"}
        + '\nsolvers\n{\n    "alpha.water.*"\n    {\n'
        + "        cAlpha          0;\n        nAlphaCorr      2;\n"
        + "        nAlphaSubCycles 1;\n        MULESCorr       yes;\n"
        + "        nLimiterIter    5;\n        solver          smoothSolver;\n"
        + "        smoother        symGaussSeidel;\n"
        + "        tolerance       1e-8;\n        relTol          0;\n    }\n\n"
        + '    "(U|k|omega)"\n    {\n'
        + "        solver          smoothSolver;\n        smoother        symGaussSeidel;\n"
        + "        tolerance       1e-7;\n        relTol          0.1;\n    }\n\n"
        + '    "(U|k|omega)Final"\n    {\n'
        + "        solver          smoothSolver;\n        smoother        symGaussSeidel;\n"
        + "        tolerance       1e-7;\n        relTol          0;\n    }\n\n"
        + "    p_rgh\n    {\n"
        + "        solver          GAMG;\n        smoother        DICGaussSeidel;\n"
        + "        tolerance       1e-7;\n        relTol          0.1;\n        maxIter         50;\n"
        + "    }\n\n"
        + "    p_rghFinal\n    {\n"
        + "        solver          GAMG;\n        smoother        DICGaussSeidel;\n"
        + "        tolerance       1e-8;\n        relTol          0;\n        maxIter         50;\n"
        + "    }\n}\n\n"
        + "PIMPLE\n{\n"
        + "    momentumPredictor       no;\n"
        + "    nOuterCorrectors        1;\n"
        + "    nCorrectors             2;\n"
        + "    nNonOrthogonalCorrectors 0;\n"
        + "    pRefCell                0;\n"
        + "    pRefValue               0;\n\n"
        + "    maxCo                   1;\n"
        + "    maxAlphaCo              1;\n"
        + "    rDeltaTSmoothingCoeff   0.1;\n"
        + "    rDeltaTDampingCoeff     1.0;\n"
        + "    nAlphaSpreadIter        0;\n"
        + "    nAlphaSweepIter         0;\n"
        + "}\n\n"
        + "relaxationFactors\n{\n    equations\n    {\n        \"U.*\"               1;\n    }\n}\n\n"
        + "// ************************************************************************* //\n"
    )
    control = (
        HEADER % {"cls": "dictionary", "obj": "controlDict"}
        + "\napplication     interPhaseChangeMRF;\n\n"
        + "startFrom       startTime;\n\n"
        + f"startTime       {start};\n\n"
        + "stopAt          endTime;\n\n"
        + f"endTime         {end};\n\n"
        + "deltaT          1;\n\n"
        + "writeControl    timeStep;\n\n"
        + f"writeInterval   {write_interval};\n\n"
        + "purgeWrite      0;\n\n"
        + "writeFormat     ascii;\n\n"
        + "writePrecision  8;\n\n"
        + "writeCompression off;\n\n"
        + "timeFormat      general;\n\n"
        + "timePrecision   8;\n\n"
        + "runTimeModifiable true;\n\n"
        + "functions\n{\n"
        + "    magSqrU\n    {\n"
        + "        type            magSqr;\n"
        + "        libs            (fieldFunctionObjects);\n"
        + "        field           U;\n"
        + "        result          magSqrU;\n"
        + "        log             false;\n"
        + "        executeControl  timeStep;\n"
        + "        writeControl    none;\n"
        + "    }\n"
        + "    solverInfo\n    {\n"
        + "        type            solverInfo;\n"
        + "        libs            (utilityFunctionObjects);\n"
        + "        fields          (p_rgh k omega \"alpha.water\");\n"
        + "        writeResidualFields no;\n"
        + "        log             true;\n"
        + "        writeControl    timeStep;\n"
        + "        writeInterval   10;\n"
        + "    }\n"
        + "    minMaxScalars\n    {\n"
        + "        type            fieldMinMax;\n"
        + "        libs            (fieldFunctionObjects);\n"
        + "        mode            component;\n"
        + '        fields          (p_rgh "alpha.water" rho);\n'
        + "        log             true;\n"
        + "        writeControl    timeStep;\n"
        + "        writeInterval   10;\n"
        + "    }\n"
        + "    flowRateIn\n    {\n"
        + "        type            surfaceFieldValue;\n"
        + "        libs            (fieldFunctionObjects);\n"
        + "        regionType      patch;\n"
        + "        name            IMP_INLET;\n"
        + "        operation       sum;\n"
        + "        fields          (phi rhoPhi);\n"
        + "        writeFields     false;\n"
        + "        log             true;\n"
        + "        writeControl    timeStep;\n"
        + "        writeInterval   10;\n"
        + "    }\n"
        + "    flowRateOut\n    {\n"
        + "        type            surfaceFieldValue;\n"
        + "        libs            (fieldFunctionObjects);\n"
        + "        regionType      patch;\n"
        + "        name            VOL_OUTLET;\n"
        + "        operation       sum;\n"
        + "        fields          (phi rhoPhi);\n"
        + "        writeFields     false;\n"
        + "        log             true;\n"
        + "        writeControl    timeStep;\n"
        + "        writeInterval   10;\n"
        + "    }\n"
        + "    alphaIntegral\n    {\n"
        + "        type            volFieldValue;\n"
        + "        libs            (fieldFunctionObjects);\n"
        + "        regionType      all;\n"
        + "        operation       volIntegrate;\n"
        + '        fields          ("alpha.water");\n'
        + "        writeFields     false;\n"
        + "        log             true;\n"
        + "        writeControl    timeStep;\n"
        + "        writeInterval   10;\n"
        + "    }\n"
        + "    forces\n    {\n"
        + "        type            forces;\n"
        + "        libs            (forces);\n"
        + f"        patches         ({walls});\n"
        + "        p               p;\n"
        + "        rho             rho;\n"
        + "        CofR            (0 0 0);\n"
        + "        log             true;\n"
        + "        writeControl    timeStep;\n"
        + "        writeInterval   10;\n"
        + "    }\n"
        + "}\n\n"
        + "// ************************************************************************* //\n"
    )
    (sys_dir / "fvSchemes").write_text(schemes)
    (sys_dir / "fvSolution").write_text(solution)
    (sys_dir / "controlDict").write_text(control)
    (sys_dir / "decomposeParDict").write_text(
        HEADER % {"cls": "dictionary", "obj": "decomposeParDict"}
        + f"\nnumberOfSubdomains {nprocs};\n\n"
        + "method          scotch;\n\n"
        + "// ************************************************************************* //\n"
    )


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        dst.symlink_to(src.resolve())
    except OSError:
        shutil.copy2(src, dst)


def build_case(
    src: Path,
    dst: Path,
    *,
    time: int,
    steps: int,
    write_interval: int,
    p0_pa: float,
    nprocs: int,
) -> dict:
    src_of = src / "openfoam" if (src / "openfoam").exists() else src
    src_t = src_of / str(time)
    if not (src_t / "p").exists():
        raise SystemExit(f"missing single-phase field: {src_t / 'p'}")
    if dst.exists():
        shutil.rmtree(dst)
    of = dst / "openfoam"
    for d in (of / str(time), of / "constant", of / "system", of / "log"):
        d.mkdir(parents=True)
    shutil.copytree(src_of / "constant", of / "constant", dirs_exist_ok=True)
    write_transport(of)
    write_g(of)
    present = set(_pm_patches(of / "constant/polyMesh"))
    for name in ("U", "k", "omega", "nut", "phi"):
        s = src_t / name
        if not s.exists():
            raise SystemExit(f"missing {s}")
        link_or_copy(s, of / str(time) / name)
    write_p_rgh(of / str(time) / "p_rgh", src_t / "p", present, p0_pa)
    write_alpha(of / str(time) / "alpha.water", present)
    write_system(of, start=time, steps=steps, write_interval=write_interval, nprocs=nprocs)
    report = {
        "src": str(src_of),
        "dst": str(of),
        "start_time": time,
        "end_time": time + steps,
        "steps": steps,
        "p0_pa": p0_pa,
        "rho_water": RHO,
        "pSat": PSAT,
        "model": "SchnerrSauer",
        "solver": "interPhaseChangeMRF",
        "nprocs": nprocs,
        "patches": sorted(present),
    }
    (dst / "cavitation_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[cavitation] wrote {of} from {src_of}@{time}, LTS {steps} steps, pSat={PSAT:g} Pa")
    return report


def solve_case(dst: Path, *, nprocs: int) -> int:
    of = dst / "openfoam" if (dst / "openfoam").exists() else dst
    log = of / "log"
    log.mkdir(parents=True, exist_ok=True)
    if nprocs > 1:
        rc = run(["decomposePar", "-force", "-case", str(of)], log=log / "decomposePar.log", tail=8)
        if rc != 0:
            return rc
        wrapper = os.environ.get("OPENFOAM_WRAPPER", "openfoam2606")
        inner = (
            f"cd {of} && mpirun -np {nprocs} interPhaseChangeMRF -parallel "
            f"> log/interPhaseChangeMRF.log 2>&1"
        )
        env = dict(os.environ, LC_ALL="C", LANG="C")
        proc = subprocess.run([wrapper, "-c", inner], capture_output=True, text=True, env=env)
        (log / "driver.log").write_text(proc.stdout + proc.stderr)
        if proc.returncode != 0:
            print((log / "interPhaseChangeMRF.log").read_text()[-2000:] if (log / "interPhaseChangeMRF.log").exists() else proc.stderr)
            return proc.returncode
        return run(["reconstructPar", "-latestTime", "-case", str(of)], log=log / "reconstructPar.log", tail=8)
    return run(
        ["interPhaseChangeMRF", "-case", str(of)],
        log=log / "interPhaseChangeMRF.log",
        tail=20,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["build", "solve", "all"])
    ap.add_argument("--src-case", default="out/coupled_v1")
    ap.add_argument("--case-dir", default="out/cavitation_v1")
    ap.add_argument("--time", type=int, default=500)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--write-interval", type=int, default=50)
    ap.add_argument("--p0-pa", type=float, default=P0_DEFAULT)
    ap.add_argument("--nprocs", type=int, default=1)
    args = ap.parse_args(argv)
    src = (LITE / args.src_case).resolve()
    dst = (LITE / args.case_dir).resolve()
    if args.stage in ("build", "all"):
        build_case(
            src, dst,
            time=args.time,
            steps=args.steps,
            write_interval=args.write_interval,
            p0_pa=args.p0_pa,
            nprocs=args.nprocs,
        )
    if args.stage in ("solve", "all"):
        rc = solve_case(dst, nprocs=args.nprocs)
        if rc != 0:
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
