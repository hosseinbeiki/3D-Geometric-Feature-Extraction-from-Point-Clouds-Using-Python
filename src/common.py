"""Shared tools: loading data, saving files, drawing images.  Owner: Mohammad."""
import hashlib
import platform
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

import config as C

ROOT = Path(C.RESULTS_DIR)


def folder(name):
    p = ROOT / name
    p.mkdir(parents=True, exist_ok=True)
    return p


def load():
    path = C.INPUT_FILE or o3d.data.PLYPointCloud().path
    pcd = o3d.io.read_point_cloud(path)
    pcd.remove_non_finite_points()
    if pcd.is_empty():
        sys.exit(f"ERROR: no points could be read from {path}")
    pts = np.asarray(pcd.points)
    d, _ = cKDTree(pts).query(pts, k=2)
    s = float(np.median(d[:, 1]))
    if s <= 0:
        sys.exit("ERROR: the cloud has many duplicate points; remove them first.")
    ext = pts.max(0) - pts.min(0)
    info = {"file": Path(path).name, "format": Path(path).suffix,
            "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            "points": len(pts), "has_color": pcd.has_colors(), "s": s,
            "size_x": ext[0], "size_y": ext[1], "size_z": ext[2],
            "min_bound": str(np.round(pts.min(0), 4)), "max_bound": str(np.round(pts.max(0), 4)),
            "python": platform.python_version(), "open3d": o3d.__version__}
    return pcd, s, info


def save_cloud(path, pcd):
    if not pcd.is_empty():
        o3d.io.write_point_cloud(str(path), pcd)


def colored(pcd, rgb):
    out = o3d.geometry.PointCloud(pcd)
    out.colors = o3d.utility.Vector3dVector(np.clip(rgb, 0, 1))
    return out


def base_colors(pcd):
    return np.asarray(pcd.colors) if pcd.has_colors() else np.full((len(pcd.points), 3), 0.35)


def project(pts, center):
    f = np.array(C.VIEW_FRONT, float)
    f /= np.linalg.norm(f)
    right = np.cross(C.VIEW_UP, f)
    right /= np.linalg.norm(right)
    up = np.cross(f, right)
    q = pts - center
    return q @ right, q @ up, q @ f          # screen x, screen y, depth (larger = nearer)


def draw(ax, pts, rgb, ref, title, size=None):
    """ref = points that define the frame, so that all panels share one scale."""
    center = (ref.min(0) + ref.max(0)) / 2
    rx, ry, _ = project(ref, center)
    if len(pts):
        x, y, z = project(pts, center)
        order = np.argsort(z)
        size = size or float(np.clip(25000 / len(pts), 0.15, 4))
        rgb = np.broadcast_to(rgb, (len(pts), 3))
        ax.scatter(x[order], y[order], c=rgb[order], s=size, linewidths=0, rasterized=True)
    ax.set_xlim(rx.min(), rx.max())
    ax.set_ylim(ry.min(), ry.max())
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=11)
    ax.axis("off")


def grid(rows, cols):
    fig, ax = plt.subplots(rows, cols, figsize=(5 * cols, 3.8 * rows), squeeze=False,
                           layout="constrained")
    return fig, ax


def save_fig(fig, path):
    fig.savefig(path, dpi=160)
    plt.close(fig)


def scalar_rgb(values, lo, hi):
    t = np.clip((values - lo) / max(hi - lo, 1e-12), 0, 1)
    rgb = plt.get_cmap("viridis")(np.nan_to_num(t))[:, :3]
    rgb[np.isnan(values)] = 0.6
    return rgb


def add_colorbar(fig, ax, lo, hi):
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(lo, hi))
    fig.colorbar(sm, ax=ax, shrink=0.8)
