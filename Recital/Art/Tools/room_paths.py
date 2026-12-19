"""Compile line segments on HallAir in metres for geometric preflight.

The direct grid samples 82 small source patches plus the soundboard reference.
One-bounce specular paths also use all 83 origins. No time, energy or
transfer function is assigned here. Receivers refer to the empty-room mesh.
"""
from pathlib import Path
import hashlib
import json
import os

import numpy as np
from numba import njit

ROOT = Path(__file__).resolve().parents[2]
GEOM = ROOT / "Geometry"
VALID = ROOT / "Validation"
# Ray endpoints lie on surfaces for reflected paths. Use a distance in metres
# rather than a constant segment fraction to avoid long-ray bias.
EPS = 2.e-7
EDGE = 2.e-10


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_tree(points, leaf_size=8):
    """Threaded median BVH. A rejected node jumps over both of its children."""
    lower = points.min(axis=1) - 2.e-9
    upper = points.max(axis=1) + 2.e-9
    center = .5 * (lower + upper)
    boxes, spans, order = [], [], []

    def visit(ids):
        index = len(boxes)
        boxes.append(np.r_[lower[ids].min(axis=0), upper[ids].max(axis=0)])
        spans.append(None)
        if len(ids) > leaf_size:
            axis = np.ptp(center[ids], axis=0).argmax()
            mid = len(ids) // 2
            ids = ids[np.argsort(center[ids, axis], kind="stable")]
            visit(ids[:mid])
            visit(ids[mid:])
            spans[index] = (len(boxes), 0, 0)
        else:
            begin = len(order)
            order.extend(ids)
            spans[index] = (len(boxes), begin, len(order))
    visit(np.arange(len(points)))
    tris = np.ascontiguousarray(points[order])
    tris[:, 1:] -= tris[:, :1]
    return (np.asarray(boxes), np.asarray(spans, np.int32),
            np.asarray(order, np.int32), tris)


@njit
def trace(a, b, tree):
    """Nearest triangle on an open segment, tested two-sided."""
    boxes, spans, ids, tris = tree
    d = b - a
    dist = np.sqrt(d[0]**2 + d[1]**2 + d[2]**2)
    if dist < 2 * EPS:
        return -1, dist
    near = EPS / dist
    far = 1. - near
    face = -1
    node = 0
    while node < len(boxes):
        lo, hi = near, far
        for k in range(3):
            if abs(d[k]) < 1.e-16:
                if a[k] < boxes[node, k] or a[k] > boxes[node, k + 3]:
                    lo = hi + 1.
                    break
            else:
                l = (boxes[node, k] - a[k]) / d[k]
                h = (boxes[node, k + 3] - a[k]) / d[k]
                lo, hi = max(lo, min(l, h)), min(hi, max(l, h))
                if lo > hi:
                    break
        if lo > hi:
            node = spans[node, 0]
            continue
        for idx in range(spans[node, 1], spans[node, 2]):
            t = tris[idx]
            x, y, z = a[0]-t[0, 0], a[1]-t[0, 1], a[2]-t[0, 2]
            dx, dy, dz = d[0], d[1], d[2]
            u, v, w = t[1, 0], t[1, 1], t[1, 2]
            i, j, k = t[2, 0], t[2, 1], t[2, 2]
            px, py, pz = dy*k-dz*j, dz*i-dx*k, dx*j-dy*i
            det = px*u + py*v + pz*w
            if abs(det) <= 1.e-22:
                continue
            s = (x*px + y*py + z*pz) / det
            if s < -EDGE or s > 1. + EDGE:
                continue
            qx, qy, qz = y*w-z*v, z*u-x*w, x*v-y*u
            r = (dx*qx + dy*qy + dz*qz) / det
            if r < -EDGE or r+s > 1. + EDGE:
                continue
            along = (i*qx + j*qy + k*qz) / det
            if near < along < far:
                far = along
                face = ids[idx]
        node += 1
    return face, dist * far if face >= 0 else dist


@njit
def grid(sources, audience, tree):
    shape = (len(audience), len(sources))
    blocker = np.full(shape, -1, np.int32)
    stop = np.zeros(shape)
    for i, end in enumerate(audience):
        for j, start in enumerate(sources):
            face, distance = trace(start, end, tree)
            reverse, _ = trace(end, start, tree)
            if (face < 0) != (reverse < 0):
                raise ValueError("Inconsistent open segment")
            blocker[i, j], stop[i, j] = face, distance
    return blocker, stop


def rowdot(a, b):
    return np.einsum("ij,ij->i", a, b)


def norm(v):
    return np.linalg.norm(v, axis=-1)


def bounces(source, audience, points, normals, tree):
    """Reflect in the infinite plane, then clip to each finite triangle."""
    base = points[:, 0]
    plane = rowdot(normals, base)
    ds = normals @ source - plane
    image = source - (2. * ds[:, None]) * normals
    dirs = np.roll(points, -1, axis=1) - points
    sides = np.cross(normals[:, None], dirs)
    sizes = norm(sides)
    # Distance to the three edge lines. This is independent of triangle area.
    sides /= sizes[:, :, None]
    paths, offsets, proposed, repeated = [], [0], 0, 0
    worst_dir = worst_length = 0.
    for end in audience:
        de = normals @ end - plane
        ids = np.flatnonzero((ds > EPS) & (de > EPS))
        p = image[ids] + (end - image[ids]) * (ds[ids] / (ds[ids]+de[ids]))[:, None]
        side = np.einsum("ijk,ijk->ij", p[:, None]-points[ids], sides[ids])
        inside = side.min(axis=1) >= -1.e-10
        proposed += int(inside.sum())
        kept = []
        for face, x in zip(ids[inside], p[inside]):
            if trace(source, x, tree)[0] >= 0 or trace(x, end, tree)[0] >= 0:
                continue
            if trace(end, x, tree)[0] >= 0 or trace(x, source, tree)[0] >= 0:
                raise ValueError("Reflected path fails reverse visibility")
            if any(norm(x-q[2]) < EPS for q in kept):
                # A shared triangulation edge has only one point of reflection.
                repeated += 1
                continue
            a, b = x-source, end-x
            xlen, ylen = norm(a), norm(b)
            length = xlen + ylen
            n = normals[face]
            worst_dir = max(worst_dir, float(norm(a/xlen-2.*np.dot(n, a/xlen)*n-b/ylen)))
            worst_length = max(worst_length, float(abs(norm(end-image[face])-length)))
            if length < norm(source-end)-EPS:
                raise ValueError("Triangle inequality violated")
            kept.append((length, int(face), x.copy()))
        paths.extend(sorted(kept, key=lambda q: (q[0], q[1])))
        offsets.append(len(paths))
    if max(worst_length, worst_dir) > 1.e-8:
        raise ValueError("Check specular geometry")
    length, face, point = zip(*paths) if paths else ([], [], [])
    return (dict(offset=np.array(offsets, np.int32), bounce_face=np.array(face, np.int32),
                 bounce_m=np.array(point).reshape(-1, 3), path_length_m=np.array(length)),
            dict(finite_face_candidates=proposed, shared_edge_duplicates=repeated,
                 retained=len(paths), largest_unit_vector_error=worst_dir,
                 largest_image_length_error_m=worst_length))


def brute(start, end, points, normals):
    """Independent plane intersection plus projected barycentric test, no BVH."""
    direction = end - start
    length = norm(direction)
    denom = normals @ direction
    ids = np.flatnonzero(abs(denom) > 1.e-13)
    t = rowdot(points[ids, 0]-start, normals[ids]) / denom[ids]
    use = (t*length > EPS) & ((1.-t)*length > EPS)
    ids, t = ids[use], t[use]
    a, b, c = points[ids].transpose(1, 0, 2)
    ea, eb = b-a, c-a
    cross = np.cross(ea, eb)
    axis = np.argmax(np.abs(cross), axis=1)
    row = np.arange(len(axis))
    def proj(u, v):
        return np.cross(u, v)[row, axis] / cross[row, axis]
    offset = start-a + t[:, None]*direction
    u, v = proj(offset, eb), proj(ea, offset)
    valid = (u >= -EDGE) & (v >= -EDGE) & (u+v <= 1.+EDGE)
    return float(t[valid].min())*length if np.any(valid) else float(length)


def distributed(sources, audience, points, normals, tree):
    """Row i in offset is a set of source slices for listener i."""
    tables = []
    totals = dict(finite_face_candidates=0, shared_edge_duplicates=0, retained=0)
    for j, src in enumerate(sources):
        table, metrics = bounces(src, audience, points, normals, tree)
        tables.append(table)
        for k, v in metrics.items():
            if k.startswith("largest"):
                totals[k] = max(totals.get(k, 0.), v)
            else:
                totals[k] += v
        if j in (0, len(sources)-1) or not (j+1) % 10:
            print(j+1, "of", len(sources), "sources,", totals["retained"], "paths", flush=True)
    offsets = np.empty((len(audience), len(sources)+1), np.int32)
    cursor = 0
    keys = ("bounce_face", "bounce_m", "path_length_m")
    packed = {k: [] for k in keys}
    for i in range(len(audience)):
        offsets[i, 0] = cursor
        for j, table in enumerate(tables):
            lo, hi = table["offset"][i:i+2]
            for k in keys:
                packed[k].append(table[k][lo:hi])
            cursor += hi-lo
            offsets[i, j+1] = cursor
    if cursor != totals["retained"]:
        raise ValueError("Count mismatch")
    result = dict(offset=offsets, **{k: np.concatenate(v) for k, v in packed.items()})
    n_paths = np.diff(offsets, axis=1)
    a, b = np.divmod(np.repeat(np.arange(n_paths.size), n_paths.ravel()), len(sources))
    length = norm(sources[b]-result["bounce_m"]) + norm(audience[a]-result["bounce_m"])
    np.testing.assert_allclose(length, result["path_length_m"], atol=1.e-10, rtol=0.)
    totals["reference_only"] = int(n_paths[:, 0].sum())
    totals["patches_only"] = int(n_paths[:, 1:].sum())
    return result, totals


def verify(data, points, normals):
    """Compare independent open-segment lengths for every receiver."""
    src, seats = data["source_m"], data["listener_m"]
    err = []
    for i, end in enumerate(seats):
        for j in (0, 1 + (37*i) % (len(src)-1)):
            d = brute(src[j], end, points, normals)
            err.append(abs(d-data["stop_m"][i, j]))
        nonempty = np.flatnonzero(np.diff(data["offset"][i]))
        if len(nonempty):
            for j in np.unique([nonempty[0], nonempty[(i*41) % len(nonempty)]]):
                lo, hi = data["offset"][i, j:j+2]
                x = data["bounce_m"][lo + i % (hi-lo)]
                for a, b in ((src[j], x), (x, end)):
                    err.append(abs(brute(a, b, points, normals)-norm(a-b)))
    if max(err) > 1.e-7:
        raise ValueError(("Independent check", max(err)))
    return dict(segments=len(err), all_triangles_per_segment=len(points), max_error_m=float(max(err)))


def main():
    source = GEOM / "HallAir.npz"
    target = GEOM / "Paths.npz"
    digest = sha(source)
    if digest != json.loads((VALID/"HallAir.json").read_text(encoding="utf8"))["sha256"]:
        raise ValueError("Refresh HallAir and its report together")
    with np.load(source, allow_pickle=False) as f:
        room = dict(f)
    points, normals = room["vertices_m"][room["triangles"]], room["normals"]
    tree = build_tree(points)
    src = np.vstack((room["source_m"], room["patch_m"]))
    seats = np.vstack((room["receiver_m"], room["player_m"]))
    names = np.append(room["receiver_id"], "Player")
    blocker, stop = grid(src, seats, tree)
    direct = norm(seats[:, None]-src)
    if (stop <= EPS).any() or (stop > direct + EPS).any():
        raise ValueError("Range")
    open_area = (blocker[:, 1:] == -1) @ room["patch_area_m2"]
    spec, qa = distributed(src, seats, points, normals, tree)
    data = dict(schema=np.array(1, np.int32), air_sha256=np.array(digest),
                listener_id=names, listener_m=seats, source_m=src, direct_m=direct,
                patch_area_m2=room["patch_area_m2"],
                block_face=blocker, stop_m=stop, visible_area_m2=open_area, **spec)
    test = verify(data, points, normals)
    tmp = target.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **data)
    with np.load(tmp, allow_pickle=False) as saved:
        for k, v in data.items():
            np.testing.assert_array_equal(saved[k], v)
    os.replace(tmp, target)
    def groups(indices):
        key, counts = np.unique(room["material_name"][room["material_id"][indices]], return_counts=True)
        return {str(k): int(c) for k, c in zip(key, counts)}
    def summary(mask):
        counts = np.diff(data["offset"], axis=1)[mask]
        count = counts[:, 0]
        patch = counts[:, 1:].sum(axis=1)
        return dict(count=int(mask.sum()), center_visible=int((blocker[mask, 0] < 0).sum()),
                    any_patch_visible=int((open_area[mask] > 0).sum()),
                    visible_area_range_m2=[float(open_area[mask].min()), float(open_area[mask].max())],
                    reference_reflections_range=[int(count.min()), int(count.max())],
                    patch_reflections_range=[int(patch.min()),int(patch.max())],
                    listeners_with_bounce=int(((patch+count) > 0).sum()))
    report = dict(geometry_only=True, file=target.name, sha256=sha(target), air_sha256=digest,
                  units="m", endpoint_exclusion_m=EPS,
                  receiver_groups={k: summary(np.char.startswith(names, k)) for k in ("Stalls","Circle","Player")},
                  direct=dict(segments=int(blocker.size), clear=int((blocker < 0).sum()),
                              first_obstructions=groups(blocker[blocker >= 0])),
                  one_bounce=dict(**qa, materials=groups(spec["bounce_face"])), brute_force=test,
                  two_way_visibility_checks=int(blocker.size+2*len(spec["bounce_face"])),
                  caveat="Geometric visibility on the empty hall mesh. Paths have no acoustic weights or timing.")
    (VALID/"Paths.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")
    print("Verified", blocker.size, "direct segments and", qa["retained"],
          "one-bounce paths across", len(seats), "listeners.")


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        main()
