"""Step 1: check the setup and run the whole pipeline once.

Run:   python src/step01_check.py          (no window)
       python src/step01_check.py --show   (3D view of the plane)
"""
import json
import platform
import sys

import numpy as np
import open3d as o3d

import config as cfg


def load_cloud():
    if cfg.DATA_PATH is None:
        path = o3d.data.PLYPointCloud().path  # downloaded once, then cached
    else:
        path = str(cfg.DATA_PATH)
    pcd = o3d.io.read_point_cloud(path)
    if pcd.is_empty():
        sys.exit(f"ERROR: no points were read from {path}")
    return pcd, path


def main():
    for folder in (cfg.OUT_DIR, cfg.TABLE_DIR):
        folder.mkdir(parents=True, exist_ok=True)
    o3d.utility.random.seed(cfg.SEED)

    # 1) read the data and describe it
    raw, path = load_cloud()
    bounds_min = raw.get_min_bound()
    bounds_max = raw.get_max_bound()
    spacing = float(np.mean(raw.compute_nearest_neighbor_distance()))

    # 2) downsample
    down = raw.voxel_down_sample(cfg.VOXEL_SIZE)

    # 3) normals
    down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(
        radius=cfg.NORMAL_RADIUS, max_nn=cfg.NORMAL_MAX_NN))

    # 4) statistical outlier removal
    clean, kept = down.remove_statistical_outlier(
        nb_neighbors=cfg.SOR_NB_NEIGHBORS, std_ratio=cfg.SOR_STD_RATIO)

    # 5) dominant plane
    plane, idx = clean.segment_plane(
        distance_threshold=cfg.RANSAC_DISTANCE, ransac_n=cfg.RANSAC_N,
        num_iterations=cfg.RANSAC_ITERATIONS, probability=1.0)
    inliers = clean.select_by_index(idx)
    outliers = clean.select_by_index(idx, invert=True)

    summary = {
        "python": platform.python_version(),
        "open3d": o3d.__version__,
        "numpy": np.__version__,
        "file": path,
        "format": path.split(".")[-1].upper(),
        "raw_points": len(raw.points),
        "bounds_min": bounds_min.round(3).tolist(),
        "bounds_max": bounds_max.round(3).tolist(),
        "dimensions": (bounds_max - bounds_min).round(3).tolist(),
        "mean_nn_distance_s": round(spacing, 5),
        "down_points": len(down.points),
        "clean_points": len(clean.points),
        "plane_abcd": [round(float(v), 4) for v in plane],
        "inliers": len(inliers.points),
        "outliers": len(outliers.points),
        "inlier_ratio": round(len(idx) / len(clean.points), 4),
    }
    for key, value in summary.items():
        print(f"{key:20s} {value}")

    o3d.io.write_point_cloud(str(cfg.OUT_DIR / "step01_down.ply"), down)
    o3d.io.write_point_cloud(str(cfg.OUT_DIR / "step01_clean.ply"), clean)
    o3d.io.write_point_cloud(str(cfg.OUT_DIR / "step01_inliers.ply"), inliers)
    o3d.io.write_point_cloud(str(cfg.OUT_DIR / "step01_outliers.ply"), outliers)
    with open(cfg.TABLE_DIR / "step01_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if "--show" in sys.argv:
        inliers.paint_uniform_color([1.0, 0.0, 0.0])
        outliers.paint_uniform_color([0.6, 0.6, 0.6])
        o3d.visualization.draw_geometries([inliers, outliers])


if __name__ == "__main__":
    main()
