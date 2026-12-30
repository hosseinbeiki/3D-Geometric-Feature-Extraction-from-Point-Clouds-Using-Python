"""The processing steps. Each member reads and explains their own section."""
import time

import numpy as np
import open3d as o3d
import pandas as pd
from scipy.spatial import cKDTree

import config as C


# ---------------- Voxel downsampling (Parsa) ----------------
def voxel(pcd, size):
    t = time.perf_counter()
    down = pcd.voxel_down_sample(size)
    return down, time.perf_counter() - t


def voxel_stats(raw, down, runtime):
    # distance from every raw point to the nearest remaining point = lost geometry
    d, _ = cKDTree(np.asarray(down.points)).query(np.asarray(raw.points))
    n0, n1 = len(raw.points), len(down.points)
    return {"initial_points": n0, "final_points": n1, "reduction_pct": 100 * (1 - n1 / n0),
            "runtime_s": runtime, "mean_error_m": d.mean(),
            "p95_error_m": np.percentile(d, 95)}


# ---------------- Outlier removal and normals (Hossein) ----------------
def sor(pcd, std):
    t = time.perf_counter()
    clean, idx = pcd.remove_statistical_outlier(C.SOR_NB, std)
    runtime = time.perf_counter() - t
    return clean, pcd.select_by_index(idx, invert=True), runtime


def normals(pcd, radius):
    """Return a copy of the cloud with normals, all turned toward the sensor at (0,0,0)."""
    out = o3d.geometry.PointCloud(pcd)
    t = time.perf_counter()
    out.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius, C.MAX_NN))
    # min_nn: where the radius holds fewer than MIN_NN points, use the MIN_NN nearest instead
    pts = np.asarray(out.points)
    k = min(C.MIN_NN, len(pts))
    far = cKDTree(pts).query(pts, k=[k])[0][:, 0]     # distance to the k-th neighbor
    sparse = far > radius
    if sparse.any():
        knn = o3d.geometry.PointCloud(out)
        knn.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(k))
        nrm = np.asarray(out.normals).copy()
        nrm[sparse] = np.asarray(knn.normals)[sparse]
        out.normals = o3d.utility.Vector3dVector(nrm)
    runtime = time.perf_counter() - t
    out.orient_normals_towards_camera_location(np.zeros(3))
    return out, runtime


def normal_stats(pcd, radius):
    """Mean angle between a normal and its 10 nearest normals (lower = smoother)."""
    pts, nrm = np.asarray(pcd.points), np.asarray(pcd.normals)
    tree = cKDTree(pts)
    _, idx = tree.query(pts, k=min(11, len(pts)))
    cos = np.abs(np.einsum("nkj,nj->nk", nrm[idx[:, 1:]], nrm))
    count = tree.query_ball_point(pts, radius, return_length=True)
    return {"mean_neighbor_angle_deg": np.degrees(np.arccos(np.clip(cos, 0, 1))).mean(),
            "mean_points_in_radius": count.mean(),
            "pct_limited_by_max_nn": 100 * np.mean(count > C.MAX_NN),
            "pct_expanded_by_min_nn": 100 * np.mean(count < C.MIN_NN)}


# ---------------- RANSAC plane (Reza) ----------------
def plane_inliers(pts, nrm, model, threshold, min_cos):
    """Points close to the plane AND whose normal agrees with the plane normal."""
    near = np.abs(pts @ model[:3] + model[3]) <= threshold
    return near & (np.abs(nrm @ model[:3]) >= min_cos)


def ransac(pcd, threshold, seed):
    """RANSAC plane with a normal-angle limit (Open3D segment_plane has none).
    The cloud must already have normals."""
    if not pcd.has_normals():
        raise ValueError("ransac needs a cloud with normals; call normals() first")
    rng = np.random.default_rng(seed)
    t = time.perf_counter()
    pts, nrm = np.asarray(pcd.points), np.asarray(pcd.normals)
    min_cos = np.cos(np.radians(C.ANGLE_THRESHOLD))
    best, best_count = None, 0
    for _ in range(C.RANSAC_ITER):
        p0, p1, p2 = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(p1 - p0, p2 - p0)
        length = np.linalg.norm(n)
        if length < 1e-12:                       # the three points are on one line
            continue
        n /= length
        cand = np.append(n, -n @ p0)
        count = np.count_nonzero(plane_inliers(pts, nrm, cand, threshold, min_cos))
        if count > best_count:
            best, best_count = cand, count
    if best is None:
        raise RuntimeError("RANSAC found no plane that satisfies both limits")
    mask = plane_inliers(pts, nrm, best, threshold, min_cos)
    if mask.sum() >= 3:                          # least-squares refit on the inliers
        center = pts[mask].mean(0)
        n = np.linalg.svd(pts[mask] - center, full_matrices=False)[2][2]
        fit = np.append(n, -n @ center)
        fit_mask = plane_inliers(pts, nrm, fit, threshold, min_cos)
        if fit_mask.sum() >= best_count:         # keep the refit only if it is not worse
            best, mask = fit, fit_mask
    runtime = time.perf_counter() - t
    model = best
    if model[np.argmax(np.abs(model[:3]))] < 0:   # one sign convention for all runs
        model = -model
    return model, np.flatnonzero(mask), runtime


def angle(a, b):
    return float(np.degrees(np.arccos(np.clip(abs(np.dot(a, b)), 0, 1))))


def spread(models):
    """RMS angle (deg) of the plane normals around their mean direction."""
    n = np.array([m[:3] for m in models])
    n *= np.where(n @ n[0] < 0, -1, 1)[:, None]
    mean = n.mean(0) / np.linalg.norm(n.mean(0))
    return float(np.sqrt(np.mean([angle(v, mean) ** 2 for v in n])))


# ---------------- Geometric features (Erfan) ----------------
FEATURES = ["planarity", "surface_variation", "roughness", "nn_distance"]


def features(pcd, radius):
    pts = np.asarray(pcd.points)
    n = len(pts)
    tree = cKDTree(pts)
    k = min(C.MAX_NN, n)
    out = np.full((n, 3), np.nan)
    for a in range(0, n, 5000):                       # chunks keep memory low
        p = pts[a:a + 5000]
        _, idx = tree.query(p, k=k, distance_upper_bound=radius)
        valid = idx < n                               # missing neighbors have index n
        count = valid.sum(1)
        near = pts[np.where(valid, idx, 0)]
        mean = (near * valid[..., None]).sum(1) / count[:, None]
        q = (near - mean[:, None]) * valid[..., None]
        cov = np.einsum("nki,nkj->nij", q, q) / count[:, None, None]
        val, vec = np.linalg.eigh(cov)                # ascending: l3, l2, l1
        l3, l2, l1 = np.maximum(val, 0).T
        ok = (count >= 4) & (l1 > 0)
        rows = np.column_stack([(l2 - l3) / np.where(ok, l1, 1),
                                l3 / np.where(ok, l1 + l2 + l3, 1),
                                np.abs(np.einsum("ni,ni->n", p - mean, vec[:, :, 0]))])
        out[a:a + 5000][ok] = rows[ok]
    df = pd.DataFrame(out, columns=FEATURES[:3])
    d, _ = tree.query(pts, k=2)
    df["nn_distance"] = d[:, 1]
    return df


def feature_summary(f):
    row = {"valid_pct": 100 * f.planarity.notna().mean()}
    for c in FEATURES:
        row[f"{c}_mean"], row[f"{c}_std"] = f[c].mean(), f[c].std()
    return row
