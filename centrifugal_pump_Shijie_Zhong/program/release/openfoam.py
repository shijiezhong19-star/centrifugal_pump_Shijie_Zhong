# =====================================================================
#  Clear Edition  ·  Doctor Zhong Shijie 开发
# =====================================================================
from __future__ import annotations
import json
import os
import re
import shlex
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
OPENFOAM_WRAPPER = os.environ.get('OPENFOAM_WRAPPER', 'openfoam2606')
MANIFEST_FILENAME = 'manifest.json'

def _wrapper_env() -> dict:
    env = dict(os.environ)
    env.setdefault('LC_ALL', 'C')
    env.setdefault('LANG', 'C')
    return env
BACKEND_NAME = 'OpenFOAM'
SOURCE_NAME = 'openfoam'
_NONORTHO_NOTE = 'Non-orthogonality and related metrics are recorded as printed by checkMesh. The official acceptance gate, including the max non-orthogonality threshold, is decided upstream. This interface does not relax it or declare a pass.'

class OpenFOAMError(RuntimeError):
    pass

def _quiet(message: str) -> None:
    pass

def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')

def parse_check_mesh_log(log_text: str) -> dict:
    text = str(log_text)
    stats: dict[str, int | None] = {}
    for key in ('points', 'faces', 'internal faces', 'cells', 'boundary patches'):
        match = re.search(f'^\\s*{re.escape(key)}:\\s+(\\d+)', text, re.M)
        stats[key.replace(' ', '_')] = int(match.group(1)) if match else None
    max_non_ortho = None
    avg_non_ortho = None
    match = re.search('Mesh non-orthogonality Max:\\s*([0-9.eE+-]+)\\s+average:\\s*([0-9.eE+-]+)', text)
    if match:
        max_non_ortho = float(match.group(1))
        avg_non_ortho = float(match.group(2))
    max_skewness = None
    match = re.search('Max skewness\\s*=\\s*([0-9.eE+-]+)', text)
    if match:
        max_skewness = float(match.group(1))
    max_aspect_ratio = None
    match = re.search('Max aspect ratio\\s*=\\s*([0-9.eE+-]+)', text)
    if match:
        max_aspect_ratio = float(match.group(1))
    patches: list[dict] = []
    in_patch_section = False
    for line in text.splitlines():
        if 'Checking patch topology' in line:
            in_patch_section = True
            continue
        if in_patch_section:
            match = re.match('^\\s{4}(\\S+)\\s+(\\d+)\\s+(\\d+)\\s+(ok|failed)', line)
            if match:
                patches.append({'name': match.group(1).strip('"'), 'faces': int(match.group(2)), 'points': int(match.group(3)), 'topology': match.group(4)})
            elif line.strip() and (not line.startswith('    ')):
                in_patch_section = False
    failed_lines = [line.strip() for line in text.splitlines() if re.search('\\bfailed\\b|\\bfailure\\b', line, re.I)]
    failed_checks = None
    match = re.search('Failed\\s+(\\d+)\\s+mesh checks', text)
    if match:
        failed_checks = int(match.group(1))
    mesh_ok = 'Mesh OK.' in text
    has_failed = 'Failed' in text
    if mesh_ok and (not has_failed):
        error = None
    elif has_failed:
        error = 'checkMesh log contains Failed row (v2606 exit code is unreliable,, trust the log text)'
    else:
        error = "checkMesh log has no 'Mesh OK.'"
    return dict(ok=bool(mesh_ok and (not has_failed)), mesh_ok=mesh_ok, points=stats['points'], faces=stats['faces'], internal_faces=stats['internal_faces'], cells=stats['cells'], boundary_patches=stats['boundary_patches'], patches=patches, max_non_orthogonality=max_non_ortho, avg_non_orthogonality=avg_non_ortho, max_skewness=max_skewness, max_aspect_ratio=max_aspect_ratio, failed_checks=failed_checks, failed_lines=failed_lines, error=error)

def check_mesh(workdir: str | Path, *, log_path: str | Path | None=None, all_geometry: bool=True, all_topology: bool=False, timeout: float | None=None, logger: Callable[[str], None]=print) -> dict:
    wd = Path(workdir).resolve()
    if not (wd / 'system' / 'controlDict').is_file() and (not (wd / 'constant').is_dir()):
        raise FileNotFoundError(f'does not look like an OpenFOAM case directory: {wd}')
    wrapper = OPENFOAM_WRAPPER
    if shutil.which(wrapper) is None:
        raise OpenFOAMError(f'cannot find OpenFOAM wrapper {wrapper!r}; install the site wrapper or set OPENFOAM_WRAPPER (is not allowed source bashrc fallback)')
    args = ['checkMesh', '-case', str(wd)]
    if all_geometry:
        args.append('-allGeometry')
    if all_topology:
        args.append('-allTopology')
    cmd = ' '.join((shlex.quote(part) for part in args))
    log = Path(log_path) if log_path is not None else wd / 'checkMesh.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    logger(f'run checkMesh: {wrapper} -c {cmd!r}  (log={log})')
    returncode = None
    timed_out = False
    with open(log, 'w', encoding='utf-8', errors='replace') as log_file:
        try:
            proc = subprocess.run([wrapper, '-c', cmd], cwd=str(wd), stdout=log_file, stderr=subprocess.STDOUT, timeout=timeout, env=_wrapper_env())
            returncode = int(proc.returncode)
        except subprocess.TimeoutExpired:
            timed_out = True
    parsed = parse_check_mesh_log(log.read_text(encoding='utf-8', errors='replace'))
    error = parsed['error']
    if timed_out:
        error = f'checkMesh timed out (timeout={timeout}), process was killed'
    elif returncode != 0:
        error = error or f'checkMesh non-zero exit code: {returncode}'
    parsed.update(dict(command=cmd, wrapper=wrapper, workdir=str(wd), log=str(log), returncode=returncode, timed_out=timed_out, ok=bool(parsed['ok'] and returncode == 0 and (not timed_out)), error=error))
    return parsed

def resolve_manifest_path(case_dir: str | Path, manifest_path: str | Path | None=None) -> Path:
    if manifest_path is not None:
        return Path(manifest_path).resolve()
    return Path(case_dir).resolve() / MANIFEST_FILENAME

def read_manifest(manifest_path: str | Path) -> dict:
    path = Path(manifest_path)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise OpenFOAMError(f'manifest is not valid JSON: {path} ({exc})') from exc
    if not isinstance(data, dict):
        raise OpenFOAMError(f'manifest top level must be a JSON object: {path}')
    return data

def write_manifest(manifest_path: str | Path, data: dict) -> None:
    path = Path(manifest_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    os.replace(tmp, path)

def run(case_dir: str | Path, *, manifest_path: str | Path | None=None, log_path: str | Path | None=None, all_geometry: bool=True, all_topology: bool=False, timeout: float | None=None, logger: Callable[[str], None] | None=None) -> dict:
    wd = Path(case_dir).resolve()
    if not (wd / 'constant' / 'polyMesh').is_dir():
        raise FileNotFoundError(f'missing constant/polyMesh, case directory must already be mesh written earlier by the interface: {wd}')
    mpath = resolve_manifest_path(wd, manifest_path)
    manifest = read_manifest(mpath)
    result = check_mesh(wd, log_path=log_path, all_geometry=all_geometry, all_topology=all_topology, timeout=timeout, logger=logger if logger is not None else _quiet)
    stage = manifest.get('openfoam')
    if not isinstance(stage, dict):
        stage = {}
    stage.update(dict(backend=BACKEND_NAME, source=SOURCE_NAME, case_dir=str(wd), check_mesh=result, note=_NONORTHO_NOTE, updated_utc=_utc_now()))
    stage.setdefault('solver', {'status': 'not_run', 'reason': 'this release step only keeps the solver-interface hook, no solver was run'})
    manifest['openfoam'] = stage
    write_manifest(mpath, manifest)
    return dict(ok=bool(result['ok']), case_dir=str(wd), manifest_path=str(mpath), check_mesh=result, openfoam=stage)
_SOLVER_RUNNER: Callable[[Path, dict, dict], dict] | None = None

def run_solver(case_dir: str | Path, *, manifest_path: str | Path | None=None, runner: Callable[[Path, dict, dict], dict] | None=None, **options: Any) -> dict:
    active = runner if runner is not None else _SOLVER_RUNNER
    if active is None:
        raise OpenFOAMError('solver hook is not registered: this release step only runs checkMesh; enabling a solver requires a separate author decision and register_solver_runner register an implementation')
    wd = Path(case_dir).resolve()
    if not (wd / 'constant' / 'polyMesh').is_dir():
        raise FileNotFoundError(f'missing constant/polyMesh: {wd}')
    mpath = resolve_manifest_path(wd, manifest_path)
    manifest = read_manifest(mpath)
    result = active(wd, manifest, dict(options))
    if not isinstance(result, dict):
        raise TypeError('solver hook must return dict (JSON contract)')
    stage = manifest.get('openfoam')
    if not isinstance(stage, dict):
        stage = {}
    stage['solver'] = result
    stage['updated_utc'] = _utc_now()
    manifest['openfoam'] = stage
    write_manifest(mpath, manifest)
    return result
