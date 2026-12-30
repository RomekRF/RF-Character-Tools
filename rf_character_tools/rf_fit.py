"""Fitting math for RF Character Tools: lining a mesh up with the RF character,
matching its pose, and working out bone weights.

No bpy in here, only numpy (Blender ships it), so every function can be tested
outside Blender. Points are (n, 3) float arrays in one shared space (the
operators use armature space). Weights are dense (vertices, bones) arrays.
"""

import heapq
import itertools
import math

import numpy as np


# ═══════════════════════════════════════════════════════════════════════════════
#  Nearest points and surface samples
# ═══════════════════════════════════════════════════════════════════════════════

def nearest(src, dst, chunk=1024):
    """For each point of src: (index of the nearest point of dst, its distance)."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    n = len(src)
    idx = np.zeros(n, dtype=np.int64)
    dist = np.full(n, np.inf)
    if n == 0 or len(dst) == 0:
        return idx, dist
    dd = np.einsum('ij,ij->i', dst, dst)
    for i in range(0, n, chunk):
        s = src[i:i + chunk]
        d2 = np.einsum('ij,ij->i', s, s)[:, None] - 2.0 * (s @ dst.T) + dd[None, :]
        j = d2.argmin(axis=1)
        idx[i:i + chunk] = j
        dist[i:i + chunk] = np.sqrt(np.maximum(d2[np.arange(len(s)), j], 0.0))
    return idx, dist


def sample_surface(verts, tris, count, seed=0):
    """count points spread evenly over the triangles' area: (points, triangle of each)."""
    verts = np.asarray(verts, dtype=np.float64)
    tris = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    rng = np.random.default_rng(seed)
    if len(tris) == 0:
        pick = rng.choice(len(verts), size=min(count, len(verts)), replace=False)
        return verts[pick], np.full(len(pick), -1)
    a, b, c = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    total = area.sum()
    if total <= 0:
        pick = rng.choice(len(verts), size=min(count, len(verts)), replace=False)
        return verts[pick], np.full(len(pick), -1)
    ti = rng.choice(len(tris), size=count, p=area / total)
    r1 = np.sqrt(rng.random(count))[:, None]
    r2 = rng.random(count)[:, None]
    pts = (1 - r1) * a[ti] + r1 * (1 - r2) * b[ti] + r1 * r2 * c[ti]
    return pts, ti


def subsample(points, count, seed=0):
    points = np.asarray(points, dtype=np.float64)
    if len(points) <= count:
        return points
    rng = np.random.default_rng(seed)
    return points[rng.choice(len(points), size=count, replace=False)]


# ═══════════════════════════════════════════════════════════════════════════════
#  Rigid fit: turn, scale and place a mesh onto the RF character
# ═══════════════════════════════════════════════════════════════════════════════

def axis_rotations():
    """The 24 rotations that map axes onto axes (every way a model can be lying)."""
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            m = np.zeros((3, 3))
            for r in range(3):
                m[r, perm[r]] = signs[r]
            if np.linalg.det(m) > 0:
                out.append(m)
    return out


def rot_z(theta):
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rot_axis(axis, angle):
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / (np.linalg.norm(axis) or 1.0)
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    C = 1 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def height(points):
    return float(np.ptp(np.asarray(points)[:, 2])) if len(points) else 0.0


def _foot(points):
    lo, hi = points.min(axis=0), points.max(axis=0)
    return np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])


def stand_on(points, ref):
    """(scale, translation) making points as tall as ref and standing on its spot."""
    h = height(points)
    s = height(ref) / h if h > 1e-9 else 1.0
    t = _foot(ref) - s * _foot(points)
    return s, t


def chamfer(a, b, cap):
    """Symmetric mean nearest distance, each distance capped (stray parts count, but
    only so much)."""
    _, d1 = nearest(a, b)
    _, d2 = nearest(b, a)
    return 0.5 * (np.minimum(d1, cap).mean() + np.minimum(d2, cap).mean())


def solve_yaw_similarity(src, dst):
    """Best (scale, yaw, translation) taking src points onto dst points, turning only
    about the up (Z) axis so the mesh stays upright."""
    ms, md = src.mean(axis=0), dst.mean(axis=0)
    a, b = src - ms, dst - md
    num = np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    den = np.sum(a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1])
    theta = math.atan2(num, den)
    R = rot_z(theta)
    ra = a @ R.T
    denom = np.sum(a * a)
    s = float(np.sum(b * ra) / denom) if denom > 1e-12 else 1.0
    t = md - s * (R @ ms)
    return s, theta, t


def icp_yaw_similarity(Q, P, s, theta, t, iters=40, keep=0.8):
    """Refine (s, theta, t) so s*Rz(theta)*Q + t lies on P. Matches both ways (so
    the mesh can't shrink into a corner of the RF one) and ignores the worst
    matches each round (capes, weapons, a different arm pose)."""
    for _ in range(iters):
        R = rot_z(theta)
        X = s * (Q @ R.T) + t
        i1, d1 = nearest(X, P)
        i2, d2 = nearest(P, X)
        k1 = d1 <= np.quantile(d1, keep)
        k2 = d2 <= np.quantile(d2, keep)
        src = np.vstack([Q[k1], Q[i2[k2]]])
        dst = np.vstack([P[i1[k1]], P[k2]])
        s2, th2, t2 = solve_yaw_similarity(src, dst)
        done = (abs(s2 - s) < 1e-5 * max(s, 1e-9) and abs(th2 - theta) < 1e-5
                and np.linalg.norm(t2 - t) < 1e-5 * max(height(P), 1e-9))
        s, theta, t = s2, th2, t2
        if done:
            break
    return s, theta, t


def fit_quality(X, P, tol):
    """How well X sits on P: share of each within tol of the other, and mean gap."""
    _, d1 = nearest(X, P)
    _, d2 = nearest(P, X)
    return {
        'mesh_close': float(np.mean(d1 <= tol)),
        'rf_close': float(np.mean(d2 <= tol)),
        'mean_gap': float(d1.mean()),
    }


def fit_rigid(custom, rf, samples=1500, candidates=4, keep=0.8):
    """Find how to turn, scale and move the custom points onto the RF points.

    Tries the mesh lying every axis-aligned way, keeps the best few, refines each
    with ICP and picks the closest. Returns a dict: 'matrix' (4x4, applied on the
    left of the parts' world matrices), 'score' (gap as a share of RF height),
    'quality', 'ambiguous' (a turned-around fit scored almost as well)."""
    custom = np.asarray(custom, dtype=np.float64)
    rf = np.asarray(rf, dtype=np.float64)
    h = height(rf)
    if h <= 1e-9 or len(custom) == 0 or np.ptp(custom, axis=0).max() <= 1e-9:
        raise ValueError("Nothing to fit: a mesh has no size")
    Qs = subsample(custom, samples, seed=1)
    Ps = subsample(rf, samples, seed=2)
    cap = 0.15 * h

    coarse = []
    for R0 in axis_rotations():
        X = Qs @ R0.T
        if height(X) <= 1e-9:
            continue
        s0, t0 = stand_on(X, Ps)
        coarse.append((chamfer(s0 * X + t0, Ps, cap), R0, s0, t0))
    coarse.sort(key=lambda c: c[0])

    results = []
    for _, R0, s0, t0 in coarse[:candidates]:
        X = Qs @ R0.T
        s, th, t = icp_yaw_similarity(X, Ps, s0, 0.0, t0, keep=keep)
        R = rot_z(th) @ R0
        score = chamfer(s * (Qs @ R.T) + t, Ps, cap) / h
        results.append((score, R, s, t))
    results.sort(key=lambda r: r[0])
    score, R, s, t = results[0]

    # Facing the other way about as well? Then the mesh's shape can't tell front
    # from back, and the user should check.
    ambiguous = False
    fwd = R @ np.array([0.0, -1.0, 0.0])
    for sc, R2, _, _ in results[1:]:
        if sc <= score * 1.08 + 0.002 and (R2 @ np.array([0.0, -1.0, 0.0])) @ fwd < 0.5:
            ambiguous = True
            break

    M = np.eye(4)
    M[:3, :3] = s * R
    M[:3, 3] = t
    X = s * (Qs @ R.T) + t
    return {'matrix': M, 'scale': s, 'score': score,
            'quality': fit_quality(X, Ps, 0.03 * h), 'ambiguous': ambiguous}


def apply_matrix(M, points):
    points = np.asarray(points, dtype=np.float64)
    return points @ M[:3, :3].T + M[:3, 3]


# ═══════════════════════════════════════════════════════════════════════════════
#  Mesh topology helpers
# ═══════════════════════════════════════════════════════════════════════════════

def islands(num_verts, edges):
    """Connected-part label per vertex."""
    parent = np.arange(num_verts)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in np.asarray(edges, dtype=np.int64).reshape(-1, 2):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    roots = np.array([find(i) for i in range(num_verts)], dtype=np.int64)
    _, labels = np.unique(roots, return_inverse=True)
    return labels


def _adjacency(num_verts, edges, positions):
    adj = [[] for _ in range(num_verts)]
    for a, b in np.asarray(edges, dtype=np.int64).reshape(-1, 2):
        w = float(np.linalg.norm(positions[a] - positions[b]))
        adj[a].append((b, w))
        adj[b].append((a, w))
    return adj


def geodesic_source(num_verts, edges, positions, sources):
    """For every vertex, the source vertex nearest along the mesh's edges (-1 when
    its part has none) and the distance to it."""
    adj = _adjacency(num_verts, edges, positions)
    best = np.full(num_verts, np.inf)
    owner = np.full(num_verts, -1, dtype=np.int64)
    heap = []
    for s in np.flatnonzero(sources):
        best[s] = 0.0
        owner[s] = s
        heap.append((0.0, int(s)))
    heapq.heapify(heap)
    while heap:
        d, v = heapq.heappop(heap)
        if d > best[v]:
            continue
        for u, w in adj[v]:
            nd = d + w
            if nd < best[u]:
                best[u] = nd
                owner[u] = owner[v]
                heapq.heappush(heap, (nd, u))
    return owner, best


def smooth_free(W, edges, free, iters=4):
    """Average the weights of the free vertices with their neighbours a few times."""
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    if not free.any() or len(edges) == 0:
        return W
    n = len(W)
    touch = free[edges[:, 0]] | free[edges[:, 1]]
    e = edges[touch]
    deg = np.bincount(e.ravel(), minlength=n).astype(np.float64)
    cols = np.flatnonzero(W[np.unique(e.ravel())].sum(axis=0) > 0)
    upd = free & (deg > 0)
    for _ in range(iters):
        S = np.zeros((n, len(cols)))
        for k, c in enumerate(cols):
            S[:, k] = (np.bincount(e[:, 0], weights=W[e[:, 1], c], minlength=n)
                       + np.bincount(e[:, 1], weights=W[e[:, 0], c], minlength=n))
        Wn = W[:, cols].copy()
        Wn[upd] = 0.5 * Wn[upd] + 0.5 * S[upd] / deg[upd, None]
        W = W.copy()
        W[:, cols] = Wn
    return W


# ═══════════════════════════════════════════════════════════════════════════════
#  Weights
# ═══════════════════════════════════════════════════════════════════════════════

def barycentric(p, a, b, c):
    """Barycentric coordinates of points p in triangles (a, b, c), clamped inside."""
    v0, v1, v2 = b - a, c - a, p - a
    d00 = np.einsum('ij,ij->i', v0, v0)
    d01 = np.einsum('ij,ij->i', v0, v1)
    d11 = np.einsum('ij,ij->i', v1, v1)
    d20 = np.einsum('ij,ij->i', v2, v0)
    d21 = np.einsum('ij,ij->i', v2, v1)
    den = d00 * d11 - d01 * d01
    den = np.where(np.abs(den) < 1e-20, 1.0, den)
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    bc = np.stack([1.0 - v - w, v, w], axis=1)
    bc = np.clip(bc, 0.0, None)
    s = bc.sum(axis=1, keepdims=True)
    bc = np.where(s > 0, bc / np.where(s > 0, s, 1.0), 1.0 / 3.0)
    return bc


def surface_weights(W_src, src_verts, src_tris, tri_index, closest):
    """Weights at points on the source surface (closest point and its triangle)."""
    t = np.asarray(src_tris)[tri_index]
    bc = barycentric(closest, src_verts[t[:, 0]], src_verts[t[:, 1]], src_verts[t[:, 2]])
    return (W_src[t[:, 0]] * bc[:, 0:1] + W_src[t[:, 1]] * bc[:, 1:2]
            + W_src[t[:, 2]] * bc[:, 2:3])


def vertex_normals(verts, tris, weld_tol=0.0):
    """Area-weighted vertex normals; with weld_tol, vertices that sit on each other
    (split along UV seams) share one normal."""
    verts = np.asarray(verts, dtype=np.float64)
    tris = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    fn = np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]])
    labels = coincident_groups(verts, weld_tol) if weld_tol > 0 else np.arange(len(verts))
    k = int(labels.max()) + 1 if len(labels) else 0
    acc = np.zeros((k, 3))
    for c in range(3):
        np.add.at(acc, labels[tris[:, c]], fn)
    acc /= np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-12)
    return acc[labels]


def smooth_normals_at(verts, tris, tri_index, points, face_normals=None):
    """Smooth surface normals at points on the given triangles."""
    verts = np.asarray(verts, dtype=np.float64)
    tris = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    vn = vertex_normals(verts, tris, weld_tol=1e-5 * max(height(verts), 1e-9))
    t = tris[tri_index]
    bc = barycentric(points, verts[t[:, 0]], verts[t[:, 1]], verts[t[:, 2]])
    sn = vn[t[:, 0]] * bc[:, 0:1] + vn[t[:, 1]] * bc[:, 1:2] + vn[t[:, 2]] * bc[:, 2:3]
    ln = np.linalg.norm(sn, axis=1)
    if face_normals is not None:
        flat = ln < 1e-6
        sn[flat] = np.asarray(face_normals, dtype=np.float64)[flat]
        ln = np.linalg.norm(sn, axis=1)
    return sn / np.maximum(ln, 1e-12)[:, None]


def transfer_weights(W_src, src_verts, src_tris, tri_index, closest, src_normals,
                     verts, normals, edges, h,
                     max_gap=0.05, max_angle=60.0, rigid_size=0.05, limit=4):
    """Bone weights for a mesh from the RF mesh's surface.

    Each vertex takes the weights of the nearest point of the RF surface, but only
    when that point is close (max_gap, share of height) and faces the same way
    (max_angle): a vertex on the inside of an arm would otherwise grab the chest.
    Vertices that fail take the weights of the nearest vertex that passed, along
    the mesh (so a cape follows where it is attached), then are smoothed.
    Parts with no passing vertex keep the nearest-point weights. Small loose parts
    (shorter than rigid_size of the height: buttons, eyes, armour plates; hands
    are bigger) move with one bone. Returns (weights, matched mask, stats)."""
    verts = np.asarray(verts, dtype=np.float64)
    n = len(verts)
    W = surface_weights(W_src, src_verts, src_tris, tri_index, closest)
    gap = np.linalg.norm(verts - closest, axis=1)
    nn = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    # The source's smooth normal at the closest point. A face normal can be far
    # off a vertex normal on a low-poly mesh (RF's are), which failed vertices
    # lying right on the surface
    sn = smooth_normals_at(src_verts, src_tris, tri_index, closest, src_normals)
    facing = np.einsum('ij,ij->i', nn, sn) >= math.cos(math.radians(max_angle))
    # On the surface itself (within 0.3% of the height) there is nothing to tell apart
    matched = (gap <= max_gap * h) & (facing | (gap <= 0.003 * h))

    labels = islands(n, edges)
    owner, _ = geodesic_source(n, edges, verts, matched)
    fill = (~matched) & (owner >= 0)
    W[fill] = W[owner[fill]]
    W = smooth_free(W, edges, fill)

    rigid_parts = 0
    if rigid_size > 0 and n:
        k = int(labels.max()) + 1
        lo = np.full((k, 3), np.inf)
        hi = np.full((k, 3), -np.inf)
        np.minimum.at(lo, labels, verts)
        np.maximum.at(hi, labels, verts)
        small = (hi - lo).max(axis=1) <= rigid_size * h
        if small.any():
            sums = np.zeros((k, W.shape[1]))
            np.add.at(sums, labels, W)
            bone = sums.argmax(axis=1)
            rows = np.flatnonzero(small[labels])
            W[rows] = 0.0
            W[rows, bone[labels[rows]]] = 1.0
            rigid_parts = int(small.sum())

    W = limit_weights(W, limit)
    stats = {'matched': int(matched.sum()), 'filled': int(fill.sum()),
             'unmatched_parts_vertices': int(((~matched) & (owner < 0)).sum()),
             'rigid_parts': rigid_parts}
    return W, matched, stats


def limit_weights(W, limit=4, min_weight=0.01):
    """At most `limit` bones per vertex, tiny weights dropped, normalized to 1."""
    W = np.where(W >= min_weight, W, 0.0)
    if W.shape[1] > limit:
        cut = np.sort(W, axis=1)[:, -limit][:, None]
        keep = W >= cut
        # Ties could keep more than `limit`: drop extras by column order
        over = keep.sum(axis=1) > limit
        if over.any():
            for i in np.flatnonzero(over):
                cols = np.flatnonzero(keep[i])
                order = cols[np.argsort(-W[i, cols], kind='stable')]
                keep[i] = False
                keep[i, order[:limit]] = True
        W = np.where(keep, W, 0.0)
    s = W.sum(axis=1, keepdims=True)
    return np.where(s > 0, W / np.where(s > 0, s, 1.0), 0.0)


def fill_unweighted(W, verts, edges):
    """Give vertices with no weight the weights of the nearest weighted vertex along
    the mesh, or in space when their part has none. Returns (weights, count)."""
    has = W.sum(axis=1) > 1e-6
    empty = ~has
    if not empty.any() or not has.any():
        return W, 0
    W = W.copy()
    owner, _ = geodesic_source(len(W), edges, verts, has)
    via_mesh = empty & (owner >= 0)
    W[via_mesh] = W[owner[via_mesh]]
    rest = empty & (owner < 0)
    if rest.any():
        src = np.flatnonzero(has)
        j, _ = nearest(verts[rest], verts[src])
        W[rest] = W[src[j]]
    W = smooth_free(W, edges, via_mesh, iters=2)
    return limit_weights(W), int(empty.sum())


def segment_distance(points, heads, tails):
    """(points, bones) distance from each point to each bone's head-tail segment."""
    d = tails - heads
    dd = np.einsum('ij,ij->i', d, d)
    dd = np.where(dd < 1e-12, 1.0, dd)
    rel = points[:, None, :] - heads[None, :, :]
    t = np.clip(np.einsum('pbi,bi->pb', rel, d) / dd[None, :], 0.0, 1.0)
    closest = heads[None, :, :] + t[..., None] * d[None, :, :]
    return np.linalg.norm(points[:, None, :] - closest, axis=2)


def weight_bleed(W, verts, heads, tails, h, ratio=2.5, slack=0.05, chunk=2048):
    """Vertices whose strongest bone is far away compared with the nearest bone
    (an inner thigh following the other leg, a hand grabbing the hip)."""
    top = W.argmax(axis=1)
    weighted = W.max(axis=1) > 0
    bad = np.zeros(len(W), dtype=bool)
    for i in range(0, len(W), chunk):
        D = segment_distance(verts[i:i + chunk], heads, tails)
        d_top = D[np.arange(len(D)), top[i:i + chunk]]
        bad[i:i + chunk] = d_top > ratio * D.min(axis=1) + slack * h
    return bad & weighted


# ═══════════════════════════════════════════════════════════════════════════════
#  Pose matching: bend the RF skeleton to the mesh (T-pose vs A-pose and so on)
# ═══════════════════════════════════════════════════════════════════════════════

def _transforms(heads, parents, deltas, scales=None, axes=None, shift=None):
    """Per bone (A, c, G): a point x skinned to the bone goes to A x + c.

    deltas: each bone's rotation about its own head (in its parent's posed axes'
    rest frame), applied after its parent's. scales/axes: each bone's stretch
    along its rest axis. A stretch moves the bone's children out along the axis
    but is not passed on to them (a longer upper arm doesn't make a longer
    forearm). shift moves the whole skeleton. G is the bone's rotation alone."""
    nb = len(heads)
    A = np.zeros((nb, 3, 3))
    c = np.zeros((nb, 3))
    G = np.zeros((nb, 3, 3))
    posed_head = np.zeros((nb, 3))
    eye = np.eye(3)
    for b in _bfs_order(parents):
        p = parents[b]
        if p < 0:
            G[b] = deltas[b]
            posed_head[b] = heads[b] if shift is None else heads[b] + shift
        else:
            G[b] = G[p] @ deltas[b]
            posed_head[b] = posed_head[p] + A[p] @ (heads[b] - heads[p])
        if scales is not None and scales[b] != 1.0:
            S = eye + (scales[b] - 1.0) * np.outer(axes[b], axes[b])
            A[b] = G[b] @ S
        else:
            A[b] = G[b]
        c[b] = posed_head[b] - A[b] @ heads[b]
    return A, c, G


def bone_transforms(heads, parents, deltas, scales=None, axes=None, shift=None):
    """Per bone (A, c): x -> A x + c (see _transforms)."""
    A, c, _ = _transforms(heads, parents, deltas, scales, axes, shift)
    return A, c


def restretch(heads, parents, A, c, scales, axes):
    """Add per-bone stretch to transforms (A, c) that came from a pose without any
    (Blender's pose bones). Offsets a pose gave bones from their parents are kept."""
    nb = len(heads)
    A2 = np.zeros_like(A)
    c2 = np.zeros_like(c)
    eye = np.eye(3)
    for b in _bfs_order(parents):
        p = parents[b]
        S = eye + (scales[b] - 1.0) * np.outer(axes[b], axes[b])
        A2[b] = A[b] @ S
        head = A[b] @ heads[b] + c[b]
        if p >= 0:
            # Where the parent's stretch carries this bone's head
            head = head + (A2[p] @ heads[b] + c2[p]) - (A[p] @ heads[b] + c[p])
        c2[b] = head - A2[b] @ heads[b]
    return A2, c2


def _bfs_order(parents):
    parents = list(parents)
    children = [[] for _ in parents]
    roots = []
    for i, p in enumerate(parents):
        (roots if p < 0 else children[p]).append(i)
    order, queue = [], list(roots)
    while queue:
        b = queue.pop(0)
        order.append(b)
        queue.extend(children[b])
    return order


def deform(verts, W, A, c):
    """Linear blend skinning, the way Blender's Armature modifier and RF do it."""
    s = W.sum(axis=1, keepdims=True)
    Wn = np.where(s > 0, W / np.where(s > 0, s, 1.0), 0.0)
    M = np.einsum('vb,bij->vij', Wn, A)
    t = Wn @ c
    none = (s[:, 0] <= 0)
    M[none] = np.eye(3)
    return np.einsum('vij,vj->vi', M, verts) + t


def undeform(points, W, A, c):
    """Inverse of deform: rest positions whose skinned result is `points`."""
    s = W.sum(axis=1, keepdims=True)
    Wn = np.where(s > 0, W / np.where(s > 0, s, 1.0), 0.0)
    M = np.einsum('vb,bij->vij', Wn, A)
    t = Wn @ c
    none = (s[:, 0] <= 0)
    M[none] = np.eye(3)
    t[none] = 0.0
    return np.linalg.solve(M, (points - t)[..., None])[..., 0]


def _perpendicular_axes(u):
    u = u / (np.linalg.norm(u) or 1.0)
    helper = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    a1 = np.cross(u, helper)
    a1 /= np.linalg.norm(a1)
    a2 = np.cross(u, a1)
    return a1, a2


def limb_chains(parents, W, verts=None, min_verts=20, twig=0.08):
    """Bones that can be bent on their own: chains whose bones each carry at most one
    real child (arms, legs, head, tail), grouped per chain from its first bone.
    Small side branches (fingers, toes: what they move is shorter than `twig` of
    the mesh's height) don't count as children; they just move with the bone they
    hang from. Torso bones that branch into several limbs are left out, since
    turning them would swing every limb at once."""
    parents = np.asarray(parents, dtype=np.int64)
    nb = len(parents)
    children = [[] for _ in range(nb)]
    for i, p in enumerate(parents):
        if p >= 0:
            children[p].append(i)
    weighted = W.max(axis=1) > 0
    top = W.argmax(axis=1)
    m = np.bincount(top[weighted], minlength=nb).astype(np.float64)
    lo = np.full((nb, 3), np.inf)
    hi = np.full((nb, 3), -np.inf)
    if verts is not None:
        verts = np.asarray(verts, dtype=np.float64)
        np.minimum.at(lo, top[weighted], verts[weighted])
        np.maximum.at(hi, top[weighted], verts[weighted])
    order = _bfs_order(parents)
    for b in reversed(order):
        for c in children[b]:
            m[b] += m[c]
            lo[b] = np.minimum(lo[b], lo[c])
            hi[b] = np.maximum(hi[b], hi[c])
    if verts is not None:
        size = np.where(m > 0, np.linalg.norm(np.where(m[:, None] > 0, hi - lo, 0.0), axis=1), 0.0)
        real = (m >= min_verts) & (size >= twig * max(height(verts), 1e-9))
    else:
        real = m >= max(min_verts, 0.04 * max(int(weighted.sum()), 1))
    real_children = [[c for c in children[b] if real[c]] for b in range(nb)]

    chain_ok = np.zeros(nb, dtype=bool)
    for b in reversed(order):
        chain_ok[b] = len(real_children[b]) <= 1 and all(chain_ok[c] for c in real_children[b])

    chains = []
    for b in order:
        p = parents[b]
        if p < 0 or not real[b] or not chain_ok[b] or (chain_ok[p] and real[p]):
            continue
        chain, x = [], b
        while True:
            chain.append(x)
            if not real_children[x]:
                break
            x = real_children[x][0]
        chains.append(chain)
    return chains


def chain_axes(heads, tails, parents, chains):
    """Per bone, the direction it runs in the rest pose: towards the next bone of
    its chain, or along the bone itself for the rest."""
    axes = np.asarray(tails, dtype=np.float64) - np.asarray(heads, dtype=np.float64)
    for chain in chains:
        for a, b in zip(chain, chain[1:]):
            d = heads[b] - heads[a]
            if np.linalg.norm(d) > 1e-9:
                axes[a] = d
    n = np.linalg.norm(axes, axis=1, keepdims=True)
    return np.where(n > 1e-9, axes / np.where(n > 1e-9, n, 1.0), np.array([0.0, 0.0, 1.0]))


def fit_pose(heads, tails, parents, rf_verts, W, target, h, rf_tris=None, sample=400,
             target_sample=2000, min_verts=20, accept=0.85, max_angle=90.0, cap=0.12,
             stretch=True, max_stretch=0.25, min_stretch=0.10, stance=None, target_verts=None,
             progress=None):
    """Bend (and, with stretch, lengthen or shorten) the RF skeleton's limbs so the
    RF mesh takes the target points' pose and limb lengths.

    Each limb is worked on by itself. Every round tries a bend at each of its
    joints, each followed by the best change of the limb's length, and keeps
    the one that brings the limb and the target closest together. Rounds stop
    when nothing helps much (accept), so limbs that already match stay put. The
    limb's last bone (hand, foot, head) keeps its size.

    target_verts are the target mesh's own vertices; with them a limb's length is
    measured between real vertices instead of sampled points. The measurement
    runs to the fingertips, so an open hand against a fist reads as a few percent
    of arm length: changes under min_stretch are left alone.

    stance (from leg_stance) says the target stands higher or lower than the RF
    character: the legs are made longer or shorter so the feet stand on
    stance['floor'] (and the whole skeleton is first moved by stance['shift'],
    normally 0).

    Returns a dict: deltas (per bone 3x3 rotation), scales and axes (per bone
    stretch along its axis), shift (of the whole skeleton), moved [(bone,
    degrees)], stretched [(first bone of the limb, factor)], chains."""
    heads = np.asarray(heads, dtype=np.float64)
    tails = np.asarray(tails, dtype=np.float64)
    parents = np.asarray(parents, dtype=np.int64)
    rf_verts = np.asarray(rf_verts, dtype=np.float64)
    nb = len(heads)
    target = np.asarray(target, dtype=np.float64)
    tip_pts = np.asarray(target_verts, dtype=np.float64) if target_verts is not None else target
    shift = np.array([0.0, 0.0, float(stance['shift'])]) if stance else None
    Q = subsample(target, target_sample, seed=3)
    capd = cap * h
    deltas = np.repeat(np.eye(3)[None], nb, axis=0)
    scales = np.ones(nb)
    # Points spread evenly over the RF surface (like the target's), with the
    # weights there; a mesh's vertices bunch up where it has detail
    if rf_tris is not None and len(rf_tris):
        S, ti = sample_surface(rf_verts, rf_tris, 12000, seed=6)
        t = np.asarray(rf_tris)[ti]
        bc = barycentric(S, rf_verts[t[:, 0]], rf_verts[t[:, 1]], rf_verts[t[:, 2]])
        WS = W[t[:, 0]] * bc[:, 0:1] + W[t[:, 1]] * bc[:, 1:2] + W[t[:, 2]] * bc[:, 2:3]
    else:
        S, WS = rf_verts, W
    children = [[] for _ in range(nb)]
    for i, p in enumerate(parents):
        if p >= 0:
            children[p].append(i)

    def subtree(b):
        out, stack = [], [b]
        while stack:
            x = stack.pop()
            out.append(x)
            stack.extend(children[x])
        return out

    rng = np.random.default_rng(4)
    coarse = np.radians(np.linspace(-max_angle, max_angle, 11))
    fine = np.radians(np.arange(-9.0, 9.0 + 1e-6, 3.0))
    chains = limb_chains(parents, W, rf_verts, min_verts)
    axes = chain_axes(heads, tails, parents, chains)
    moved, stretched = {}, []
    rf_floor = S[:, 2].min()
    stood = set()

    def stand(chain):
        """Length factor for a leg that puts its lowest point on the target's floor."""
        bones = chain[:-1]
        mass = WS[:, subtree(chain[0])].sum(axis=1)
        idx = np.flatnonzero(mass > 0.5)
        if not bones or len(idx) < min_verts:
            return
        Vs, Ws = S[idx], WS[idx]

        def low(f):
            sc = scales.copy()
            sc[bones] = f
            A, c, _ = _transforms(heads, parents, deltas, sc, axes, shift)
            return deform(Vs, Ws, A, c)[:, 2].min() - stance['floor']

        lo, hi = 1.0 - max_stretch, 1.0 + max_stretch
        if low(lo) * low(hi) > 0:
            f = lo if abs(low(lo)) < abs(low(hi)) else hi
        else:
            for _ in range(30):
                mid = 0.5 * (lo + hi)
                if low(lo) * low(mid) <= 0:
                    hi = mid
                else:
                    lo = mid
            f = 0.5 * (lo + hi)
        scales[bones] = f
        stood.add(chain[0])

    if stance:
        for chain in chains:
            mass = WS[:, subtree(chain[0])].sum(axis=1) > 0.5
            if mass.any() and S[mass, 2].min() < rf_floor + 0.03 * h:
                stand(chain)

    for ci, chain in enumerate(chains):
        if progress:
            progress(ci, len(chains))
        root = chain[0]
        mass = WS[:, subtree(root)].sum(axis=1)
        idx = np.flatnonzero(mass > 0.5)
        if len(idx) < min_verts:
            continue
        # The limb's share of the surface: lets both directions of the distance
        # count the same
        share = len(idx) / len(S)
        limb_V, limb_W = S[idx], WS[idx]     # every sample of the limb, for measuring its tip
        if len(idx) > sample:
            idx = rng.choice(idx, size=sample, replace=False)
        Vs, Ws = S[idx], WS[idx]
        A, c, _ = _transforms(heads, parents, deltas, scales, axes, shift)
        pivot = A[root] @ heads[root] + c[root]
        # Only the limb moves, and it stays within reach of its first joint: the
        # target points further out and the rest of the RF mesh are fixed
        reach = np.linalg.norm(deform(Vs, Ws, A, c) - pivot, axis=1).max() * (1.0 + max_stretch) + capd
        Qn = Q[np.linalg.norm(Q - pivot, axis=1) <= reach]
        if len(Qn) < 10:
            continue
        rest_idx = np.flatnonzero(mass <= 0.5)
        if len(rest_idx) > 3000:
            rest_idx = rng.choice(rest_idx, size=3000, replace=False)
        static = deform(S[rest_idx], WS[rest_idx], A, c)
        q_static = nearest(Qn, static)[1] if len(static) else np.full(len(Qn), np.inf)
        qq = np.einsum('ij,ij->i', Qn, Qn)
        Tn = tip_pts[np.linalg.norm(tip_pts - pivot, axis=1) <= reach]
        t_static = nearest(Tn, static)[1] if len(static) else np.full(len(Tn), np.inf)
        # The limb's own vertices, for its tip (surface samples without a mesh)
        if rf_tris is not None and len(rf_tris):
            vmass = W[:, subtree(root)].sum(axis=1) > 0.5
            tipV, tipW = rf_verts[vmass], W[vmass]
        else:
            tipV, tipW = limb_V, limb_W
        in_sub = {b: Ws[:, subtree(b)].sum(axis=1) > 0.5 for b in chain}
        stretch_bones = chain[:-1]

        def score(pts):
            # One distance matrix serves both directions
            d2 = np.einsum('ij,ij->i', pts, pts)[:, None] - 2.0 * (pts @ Qn.T) + qq[None, :]
            d2 = np.maximum(d2, 0.0)
            return (np.minimum(np.sqrt(d2.min(axis=1)), capd).mean()
                    + np.minimum(np.minimum(np.sqrt(d2.min(axis=0)), q_static), capd).sum()
                    / (len(Q) * share))

        def pose(dl, sc):
            A, c, G = _transforms(heads, parents, dl, sc, axes, shift)
            return deform(Vs, Ws, A, c), A, c, G

        def search_bend(b, pts, A, c):
            """Best turn of bone b (and what hangs from it) about its joint."""
            m = in_sub[b]
            if m.sum() < 5:
                return None
            piv = A[b] @ heads[b] + c[b]
            a1, a2 = _perpendicular_axes(A[b] @ axes[b])
            part = pts[m] - piv
            trial = pts.copy()

            def err(R):
                trial[m] = part @ R.T + piv
                return score(trial)

            best, best_R = err(np.eye(3)), np.eye(3)
            for al in coarse:
                Ra = rot_axis(a1, al)
                for be in coarse:
                    R = rot_axis(a2, be) @ Ra
                    e = err(R)
                    if e < best:
                        best, best_R = e, R
            R0 = best_R
            for al in fine:
                for be in fine:
                    R = rot_axis(a2, be) @ rot_axis(a1, al) @ R0
                    e = err(R)
                    if e < best:
                        best, best_R = e, R
            return best_R

        floor = rf_floor + (shift[2] if shift is not None else 0.0)

        def search_length(dl, sc, e_now):
            """Length factor that puts the limb's tip where the target's limb ends:
            (factor, error), or the current ones when it isn't clearly needed.
            Surface distance barely changes when a limb slides along itself, so
            the tip is measured directly. Limbs that end on the floor (legs) are
            left to the leg/torso split."""
            cur = float(sc[stretch_bones[0]]) if stretch_bones else 1.0
            if not stretch or not stretch_bones:
                return cur, e_now
            A, c, _ = _transforms(heads, parents, dl, sc, axes, shift)
            pts = deform(limb_V, limb_W, A, c)
            piv = A[root] @ heads[root] + c[root]
            far = np.linalg.norm(pts - piv, axis=1)
            tip = pts[far >= np.quantile(far, 0.97)].mean(axis=0)
            if tip[2] < floor + 0.1 * h:
                return cur, e_now
            u = tip - piv
            u /= np.linalg.norm(u) or 1.0
            last = chain[-1]
            span = (A[last] @ heads[last] + c[last] - piv) @ u
            if span < 0.05 * h:
                return cur, e_now
            # Target vertices that belong to this limb: nearer to it than to the
            # rest of the RF mesh. Where each side's outer half ends is compared.
            d_t = nearest(Tn, pts)[1]
            mine = (d_t < t_static) & (d_t <= capd)
            p_rf = (deform(tipV, tipW, A, c) - piv) @ u
            p_t = (Tn[mine] - piv) @ u
            if not len(p_rf) or not len(p_t):
                return cur, e_now
            half = 0.5 * p_rf.max()
            p_rf, p_t = p_rf[p_rf >= half], p_t[p_t >= half]
            if len(p_rf) < 5 or len(p_t) < 5:
                return cur, e_now
            t_rf = np.quantile(p_rf, 0.98)
            t_q = np.quantile(p_t, 0.98)
            f = cur * (1.0 + (t_q - t_rf) / span)
            f = float(min(max(f, 1.0 - max_stretch), 1.0 + max_stretch))
            if abs(f - cur) < 0.01 or abs(f - 1.0) < min_stretch:
                return cur, e_now
            t = sc.copy()
            t[stretch_bones] = f
            e = score(pose(dl, t)[0])
            # The surface must not end up further away for it
            return (f, e) if e <= 1.02 * e_now else (cur, e_now)

        for _ in range(len(chain) + 2):
            pts, A, c, G = pose(deltas, scales)
            e0 = score(pts)
            options = []
            f, e = search_length(deltas, scales, e0)
            if f != (float(scales[stretch_bones[0]]) if stretch_bones else 1.0):
                # A length change alone: taken when no bend does better
                options.append((min(e, e0 * 0.999), None, None, f))
            for b in chain:
                R = search_bend(b, pts, A, c)
                if R is None or np.allclose(R, np.eye(3)):
                    continue
                dl = deltas.copy()
                Gp = G[parents[b]]
                # R turns the posed limb about the posed joint; in the bone's own
                # (pre-parent) axes that is Gp^T R Gp
                dl[b] = Gp.T @ R @ Gp @ dl[b]
                e1 = score(pose(dl, scales)[0])
                f, e2 = search_length(dl, scales, e1)
                if e2 < accept * e0:
                    options.append((e2, b, (dl[b], R), f))
            if not options:
                break
            e, b, bend, f = min(options, key=lambda o: o[0])
            if b is not None:
                deltas[b] = bend[0]
                R = bend[1]
                ang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))
                moved[b] = moved.get(b, 0.0) + ang
            if stretch_bones:
                scales[stretch_bones] = f
        if stretch_bones and (root in stood or abs(scales[stretch_bones[0]] - 1.0) >= min_stretch):
            stretched.append((root, float(scales[stretch_bones[0]])))
        elif stretch_bones:
            scales[stretch_bones] = 1.0

    return {'deltas': deltas, 'scales': scales, 'axes': axes, 'shift': shift,
            'moved': list(moved.items()), 'stretched': stretched, 'chains': chains}


# ═══════════════════════════════════════════════════════════════════════════════
#  Leg length
# ═══════════════════════════════════════════════════════════════════════════════

def leg_stance(verts, rf_verts, h, min_change=0.015, max_change=0.10):
    """Whether a mesh lined up with the RF character stands higher or lower than it:
    {'shift': 0.0, 'floor': the height the mesh stands on}, for fit_pose to make
    the legs reach. None when the difference is too small to change a mesh for
    (under 1.5% of the height), or so large (over 10%) that something other than
    leg length is behind it, such as a cape that hangs below the feet.

    Only the legs change; the body above them stays where lining up put it."""
    floor = float(np.asarray(verts)[:, 2].min())
    drop = floor - float(np.asarray(rf_verts)[:, 2].min())
    if not min_change * h <= abs(drop) <= max_change * h:
        return None
    return {'shift': 0.0, 'floor': floor}


# ═══════════════════════════════════════════════════════════════════════════════
#  Sealing: vertices that sit (nearly) on each other
# ═══════════════════════════════════════════════════════════════════════════════

def coincident_groups(points, tol):
    """Label per point; points within tol of each other (directly or through a chain
    of such points) share a label."""
    points = np.asarray(points, dtype=np.float64)
    n = len(points)
    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    if n and tol > 0:
        cell = 2.0 * tol
        tol2 = tol * tol
        # Two points within tol share a cell in at least one of 8 shifted grids
        for shift in itertools.product((0.0, tol), repeat=3):
            keys = np.floor((points + np.array(shift)) / cell).astype(np.int64)
            _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
            inv = inv.ravel()
            order = np.argsort(inv, kind='stable')
            starts = np.concatenate([[0], np.cumsum(counts)])
            for g in np.flatnonzero(counts > 1):
                idx = order[starts[g]:starts[g + 1]]
                P = points[idx]
                d2 = ((P[:, None, :] - P[None, :, :]) ** 2).sum(axis=2)
                ii, jj = np.nonzero(np.triu(d2 <= tol2, k=1))
                for a, b in zip(idx[ii], idx[jj]):
                    ra, rb = find(a), find(b)
                    if ra != rb:
                        parent[ra] = rb
    roots = np.array([find(i) for i in range(n)], dtype=np.int64)
    _, labels = np.unique(roots, return_inverse=True)
    return labels.ravel()


def weld(verts, normals, edges, tol):
    """The mesh with coincident vertices counted as one: (labels, welded vertices,
    welded normals, welded edges). Weights worked out on the welded mesh and
    read back through labels are the same on both sides of every seam."""
    labels = coincident_groups(verts, tol)
    k = int(labels.max()) + 1 if len(labels) else 0
    cnt = np.bincount(labels, minlength=k).astype(np.float64)
    V = np.zeros((k, 3))
    N = np.zeros((k, 3))
    for a in range(3):
        V[:, a] = np.bincount(labels, weights=verts[:, a], minlength=k) / np.maximum(cnt, 1)
        N[:, a] = np.bincount(labels, weights=normals[:, a], minlength=k)
    ln = np.linalg.norm(N, axis=1)
    # Back-to-back duplicates cancel out: use any one of their normals
    first = np.zeros(k, dtype=np.int64)
    first[labels[::-1]] = np.arange(len(labels))[::-1]
    flat = ln < 1e-6
    N[flat] = normals[first[flat]]
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    E = labels[np.asarray(edges, dtype=np.int64).reshape(-1, 2)]
    E = E[E[:, 0] != E[:, 1]]
    return labels, V, N, E
