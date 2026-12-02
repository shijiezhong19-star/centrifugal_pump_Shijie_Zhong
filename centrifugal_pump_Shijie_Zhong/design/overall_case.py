# =====================================================================
#  Clear Edition  ·  Doctor Zhong Shijie 开发
# =====================================================================
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_PROGRAM = _ROOT / "program"
_DESIGN = Path(__file__).resolve().parent
for _p in (str(_PROGRAM), str(_DESIGN)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pumpython as K
from release import mesh as mesh_api
from release import openfoam as openfoam_api
from release import pipeline as P

import mrf_zone_cut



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
    text = Path(__file__).read_text(encoding="utf-8")
    for name in FORBIDDEN:
        for needle in (f"{name}(", f"K.{name}"):
            if needle in text:
                raise AssertionError(f"forbidden symbol found in this file: {needle!r}")



def load_inputs(inputs_dir: Path):
    task = json.loads((inputs_dir / "task.json").read_text(encoding="utf-8"))
    geometry = json.loads((inputs_dir / "geometry.json").read_text(encoding="utf-8"))
    return task, P._restore_geometry_arrays(geometry)


def _jsonable(value):
    import numpy as np

    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.floating, float)):
        f = float(value)
        return f if math.isfinite(f) else None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def main(argv=None) -> int:
    assert_forbidden_clean()

    parser = argparse.ArgumentParser(description="full-machine case: 360 deg wheel, inlet pressure / outlet flow")
    parser.add_argument("--inputs", default=str(_ROOT / "out" / "inputs"))
    parser.add_argument("--case-dir", default=str(_ROOT / "out" / "overall"))
    parser.add_argument("--solver", default="simpleFoam", choices=list(P.SOLVERS))
    parser.add_argument("--end-time", type=int, default=500)
    parser.add_argument("--timeout", type=float, default=21600.0)
    parser.add_argument("--skip-solve", action="store_true",
                        help="assemble through checkMesh only; do not start the solver")
    parser.add_argument("--ext-out", type=float, default=0.0, metavar="L_M",
                        help="impeller outlet radial extension, in m. 0.0 uses the kernel floor 1.5*dm, "
                             "so the outlet station stays near r2=117.5 mm. The kernel default 3.5*b_out=0.05355 m pushes the outlet "
                             "out to about r=170 mm, and disk friction in the extension costs about 5 m of head.")
    parser.add_argument("--ext-in", type=float, default=None, metavar="L_M",
                        help="impeller inlet axial extension, in m; kernel default is 2.0*b_in")
    parser.add_argument("--mesh-spec", default=None, metavar="JSON",
                        help="kernel mesh_spec override (JSON string or file path) to cut non-orthogonality")
    parser.add_argument("--readback", action="store_true",
                        help="after assembly, write readback fields on INLET/OUTLET (static(p)/total(p)/Utheta/rVtheta)")
    parser.add_argument("--mrf-r-cut", type=float, default=None, metavar="R_MM",
                        help="clip the MRF cellZone to r <= R_MM so the outlet extension leaves the rotating zone"
                             "(the kernel default cellLabels=range(n_cells) rotates the extension as well, "
                             "and disk friction costs about 5 m of head). See design/mrf_zone_cut.py.")
    args = parser.parse_args(argv)

    for _k in ("ext_out", "ext_in"):
        _v = getattr(args, _k)
        if _v is not None and _v > 1.0:
            raise SystemExit(f"[ERR] --{_k.replace('_', '-')} = {_v} exceeds 1 m, "
                             f"the unit is metres, not millimetres (divide a mm value by 1000)")

    inputs_dir = Path(args.inputs).expanduser().resolve()
    root = Path(args.case_dir).expanduser().resolve()
    of_dir = root / "openfoam"
    root.mkdir(parents=True, exist_ok=True)

    task, geometry = load_inputs(inputs_dir)
    z_main = int(geometry["z_main"])

    print("=== full-machine assembly ===")
    print(f"case_dir={root}")
    print(f"n_passage = z_main = {z_main} (360 deg wheel, not a single passage)")
    print(f"solver={args.solver}  end_time={args.end_time}")
    print(f"bc_mode='pump': inlet totalPressure p0={task['p_in_pa']:.6g} Pa / outlet volumetricFlowRate={task['Q_m3s']:.6g} m3/s")
    print()

    spec_over: dict = {}
    if args.mesh_spec:
        txt = args.mesh_spec
        p = Path(txt).expanduser()
        if p.is_file():
            txt = p.read_text(encoding="utf-8")
        spec_over.update(json.loads(txt))
    spec_over["ext_out"] = float(args.ext_out)
    spec_over.setdefault("n_ext_out", 1 if args.ext_out <= 0.0 else 4)
    if args.ext_in is not None:
        spec_over["ext_in"] = float(args.ext_in)
    print(f"[mesh_spec] override = {spec_over}")
    mesh_manifest = mesh_api.build_mesh(
        {"task": task, "geometry": geometry},
        of_dir,
        n_passage=z_main,
        with_quality=True,
        mesh_spec=spec_over or None,
    )
    summary = mesh_manifest["openfoam"]
    print(f"[mesh] n_cells={summary['n_cells']}  n_passage={mesh_manifest['n_passage']}")
    print(f"[mesh] patches={list(summary['patches'])}")
    if mesh_manifest.get("quality"):
        q = mesh_manifest["quality"]
        print(f"[mesh quality] max_non_ortho={q.get('max_non_ortho')}")
    print()

    check_result = openfoam_api.run(of_dir, all_geometry=False, timeout=600.0)
    check = check_result["check_mesh"]
    print(f"[checkMesh] ok={check_result['ok']}  mesh_ok={check.get('mesh_ok')}  "
          f"max_non_ortho={check.get('max_non_ortho')}")
    print()

    report = {
        "stage": "overall",
        "phi_psi_sigma_used": False,
        "calibration_done": False,
        "single_passage_simulation": False,
        "n_passage": z_main,
        "domain": "360 deg wheel (all blades, not a single passage)",
        "bc_mode": "pump",
        "bc": {
            "inlet": "U=pressureInletOutletVelocity / p=totalPressure p0=p_in_pa/rho",
            "outlet": "U=flowRateOutletVelocity volumetricFlowRate=Q_m3s / p=zeroGradient",
            "p_in_pa": float(task["p_in_pa"]),
            "q_out_m3s": float(task["Q_m3s"]),
        },
        "mesh": {
            "n_cells": summary["n_cells"],
            "patches": list(summary["patches"]),
            "quality": _jsonable(mesh_manifest.get("quality")),
        },
        "check_mesh": _jsonable(check),
    }

    if args.skip_solve or not check_result["ok"]:
        reason = ("--skip-solve" if args.skip_solve
                  else "checkMesh failed; not solving on a failed mesh")
        report["simulate"] = {"status": "skipped", "reason": reason}
        print(f"[solve] skipped: {reason}")
    else:
        setup = P.prepare_solver_case(
            of_dir, task, geometry, mesh_manifest,
            solver=args.solver, end_time=args.end_time,
            bc_mode="pump", mode="ras",
            readback=bool(args.readback),
            readback_patches=("INLET", "OUTLET") if args.readback else None,
        )
        print(f"[BC] bc_mode={setup['bc_mode']}  q_passage={setup['q_passage_m3s']:.6g} m3/s  "
              f"omega={setup['omega_mrf_rad_s']:.6g} rad/s")
        print(f"[MRF] cellZone={setup['zone']}  nonRotatingPatches={setup['mrf_non_rotating_patches']}")
        if args.mrf_r_cut is not None:
            mrf_info = mrf_zone_cut.cut_zone(
                of_dir, float(args.mrf_r_cut) * 1e-3, str(setup["zone"]))
            report["mrf_zone_cut"] = _jsonable(mrf_info)
            print(f"[MRF] clipped cellZone to r <= {args.mrf_r_cut} mm: "
                  f"rotating {mrf_info['n_cells_kept']} / stationary {mrf_info['n_cells_stationary']} "
                  f"(total {mrf_info['n_cells_total']}) -> outlet extension is outside the rotating zone")
        print()

        print(f"[solve] starting {args.solver} ...")
        solver_result = openfoam_api.run_solver(
            of_dir, runner=P._solver_runner,
            solver=args.solver, timeout=args.timeout, setup=setup,
        )
        report["simulate"] = _jsonable(solver_result)
        print(f"[solve] status={solver_result['status']}  "
              f"returncode={solver_result['returncode']}  "
              f"last_time={solver_result['last_time']}")
        if solver_result["error"]:
            print(f"[solve] error={solver_result['error']}")
        if solver_result.get("equations"):
            print("[solve] residuals (raw final step):")
            for name, item in solver_result["equations"].items():
                print(f"        {name}: {item}")

    out = root / "overall_report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    print()
    print(f"report written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
