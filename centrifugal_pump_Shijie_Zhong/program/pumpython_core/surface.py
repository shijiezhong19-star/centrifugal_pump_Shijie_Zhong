# =====================================================================
#  Clear Edition  ·  Doctor Zhong Shijie 开发
# =====================================================================
from __future__ import annotations
import struct
from pathlib import Path
import numpy as np

def _tri_normal(t: np.ndarray) -> np.ndarray:
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return np.divide(n, np.maximum(ln, 1e-12))

def _signed_volume(tris: np.ndarray) -> float:
    tris = np.asarray(tris, float)
    if len(tris) == 0:
        return 0.0
    return float(np.sum(np.einsum('ij,ij->i', tris[:, 0], np.cross(tris[:, 1], tris[:, 2]))) / 6.0)

def write_stl(path: str | Path, tris: np.ndarray, name: str='impeller', units: str='mm', strict: bool=False) -> dict:
    path = Path(path)
    tris = np.asarray(tris, float)
    if tris.ndim != 3 or tris.shape[1:] != (3, 3):
        raise ValueError('tris must be (n, 3, 3)')
    rep = tri_manifold_report(tris)
    if strict and (rep['boundary'] or rep['nonmanifold'] or rep['winding']):
        raise ValueError('STL failed the closure check %r, refusing to write %s' % (rep, path))
    path.parent.mkdir(parents=True, exist_ok=True)
    n = _tri_normal(tris)
    safe = ''.join((ch if ord(ch) < 128 else '_' for ch in str(name)))
    header = f'{safe} | units={units} | pumpstudio C'.encode('ascii')[:80]
    header = header.ljust(80, b' ')
    with path.open('wb') as fh:
        fh.write(header)
        fh.write(struct.pack('<I', len(tris)))
        rec = np.zeros(len(tris), dtype=[('n', '<3f4'), ('v', '<9f4'), ('attr', '<u2')])
        rec['n'] = n
        rec['v'] = tris.reshape(-1, 9)
        fh.write(rec.tobytes())
    vol = _signed_volume(tris)
    return dict(path=str(path), tris=int(len(tris)), bytes=path.stat().st_size, volume_mm3=abs(vol), manifold=rep, bbox_mm=[float(x) for x in tris.reshape(-1, 3).min(0).tolist() + tris.reshape(-1, 3).max(0).tolist()] if len(tris) else [0.0] * 6)

def tri_manifold_report(tris: np.ndarray) -> dict:
    tris = np.asarray(tris, float)
    if len(tris) == 0:
        return dict(verts=0, edges=0, boundary=0, nonmanifold=0, winding=0, euler=0)
    key = np.round(tris.reshape(-1, 3), 6)
    (uniq, inv) = np.unique(key, axis=0, return_inverse=True)
    f = inv.reshape(-1, 3)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], axis=0)
    ue = np.sort(e, axis=1)
    (_, uidx, cnt) = np.unique(ue, axis=0, return_inverse=True, return_counts=True)
    uidx = uidx.ravel()
    fwd = np.bincount(uidx, weights=(e[:, 0] < e[:, 1]).astype(float), minlength=len(cnt))
    return dict(verts=int(len(uniq)), edges=int(len(cnt)), boundary=int(np.sum(cnt == 1)), nonmanifold=int(np.sum(cnt > 2)), winding=int(np.sum(np.abs(fwd - cnt / 2.0) > 1e-09)), euler=int(len(uniq) - len(cnt) + len(f)))

def tri_idx_from_quads(quads) -> np.ndarray:
    q = np.asarray(quads, int)
    if q.size == 0:
        return np.empty((0, 3), int)
    return np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]], axis=0)

def _weld_points(pts, tol=1e-06):
    p = np.asarray(pts, float)
    q = np.round(p / max(float(tol), 1e-12)).astype(np.int64)
    (uniq, inv) = np.unique(q, axis=0, return_inverse=True)
    inv = inv.ravel()
    cnt = np.bincount(inv, minlength=len(uniq))
    acc = np.zeros((len(uniq), 3), float)
    np.add.at(acc, inv, p)
    return (acc / np.maximum(cnt, 1)[:, None], inv)

def coincident_face_mask(pts, faces, tol=1e-06) -> np.ndarray:
    (_v, inv) = _weld_points(pts, tol)
    f = inv[np.asarray(faces, int)]
    m = int(f.max()) + 1 if len(f) else 1
    key = np.sort(f, axis=1).astype(np.int64)
    sig = key[:, 0] * m * m + key[:, 1] * m + key[:, 2]
    order = np.argsort(key[:, 0], kind='stable')
    p = np.argsort(f, axis=1)
    sign = np.where((p[:, 0] == 0) & (p[:, 1] == 1) | (p[:, 0] == 1) & (p[:, 1] == 2) | (p[:, 0] == 2) & (p[:, 1] == 0), 1, -1)
    srt = np.lexsort((sign, sig))
    (sig_s, sign_s) = (sig[srt], sign[srt])
    drop = np.zeros(len(f), bool)
    i = 0
    while i < len(sig_s):
        j = i + 1
        while j < len(sig_s) and sig_s[j] == sig_s[i]:
            j += 1
        if j - i > 1:
            grp = srt[i:j]
            n_pos = int(np.sum(sign_s[i:j] > 0))
            n_neg = int(j - i - n_pos)
            if n_pos == n_neg:
                drop[grp] = True
            else:
                drop[grp[1:]] = True
        i = j
    return drop

def orient_faces(pts, faces, tol=1e-06):
    f = np.asarray(faces, int)
    (_v, inv) = _weld_points(pts, tol)
    w = inv[f]
    m = int(w.max()) + 1 if len(w) else 1
    edges = {}
    for k in range(len(w)):
        (a, b, c) = (int(w[k, 0]), int(w[k, 1]), int(w[k, 2]))
        for (p_, q_) in ((a, b), (b, c), (c, a)):
            (lo, hi) = (p_, q_) if p_ < q_ else (q_, p_)
            edges.setdefault(lo * m + hi, []).append((k, p_ == lo))
    flip = np.zeros(len(w), bool)
    seen = np.zeros(len(w), bool)
    comp = np.full(len(w), -1, int)
    nc = 0
    for start in range(len(w)):
        if seen[start]:
            continue
        seen[start] = True
        comp[start] = nc
        stack = [start]
        while stack:
            k = stack.pop()
            (a, b, c) = (int(w[k, 0]), int(w[k, 1]), int(w[k, 2]))
            for (p_, q_) in ((a, b), (b, c), (c, a)):
                (lo, hi) = (p_, q_) if p_ < q_ else (q_, p_)
                d_k = bool(p_ == lo)
                for (g, d_g) in edges[lo * m + hi]:
                    if g == k or seen[g]:
                        continue
                    flip[g] = not d_k ^ bool(flip[k]) ^ bool(d_g)
                    seen[g] = True
                    comp[g] = nc
                    stack.append(g)
        nc += 1
    tri = np.asarray(pts, float)[f]
    good = np.where(flip)[0]
    tri[good] = tri[good][:, ::-1]
    for c in range(nc):
        sel = comp == c
        if _signed_volume(tri[sel]) < 0.0:
            flip[sel] = ~flip[sel]
    return (flip, comp)

def tri_area(tris) -> float:
    t = np.asarray(tris, float)
    if len(t) == 0:
        return 0.0
    return float(np.sum(np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)) / 2.0)

def surface_audit(pts, faces, tol=1e-06) -> dict:
    f = np.asarray(faces, int)
    corners = np.asarray(pts, float)[f].reshape(-1, 3)
    (verts, inv) = _weld_points(corners, max(float(tol), 1e-12))
    w = inv.reshape(-1, 3)
    m = int(w.max()) + 1 if len(w) else 1
    e = np.concatenate([w[:, [0, 1]], w[:, [1, 2]], w[:, [2, 0]]], axis=0)
    key = np.sort(e, axis=1).astype(np.int64)
    k2 = key[:, 0] * m + key[:, 1]
    (uniq, einv, cnt) = np.unique(k2, return_inverse=True, return_counts=True)
    einv = einv.ravel()
    cnt_fwd = np.bincount(einv, weights=(e[:, 0] < e[:, 1]).astype(float), minlength=len(uniq))
    winding = int(np.sum(np.abs(cnt_fwd - cnt / 2.0) > 1e-09))
    tri = np.asarray(pts, float)[f]
    return dict(verts=int(len(verts)), edges=int(len(uniq)), faces=int(len(f)), boundary=int(np.sum(cnt == 1)), nonmanifold=int(np.sum(cnt > 2)), winding=int(winding), euler=int(len(verts) - len(uniq) + len(f)), volume_mm3=float(abs(_signed_volume(tri))), area_mm2=tri_area(tri))
