"""WS4 - Geometric Feature Extraction (Group 8).

خلاصه فارسی (برای اعضای گروه):
    این اسکریپت سه ویژگی هندسی محلی را برای همه نقاط
    data/processed/step01_clean.ply محاسبه می‌کند:
      1) Planarity = (lambda2 - lambda3) / lambda1
      2) Surface Variation = lambda3 / (lambda1 + lambda2 + lambda3)
      3) Point Density Indicator = فاصله تا نزدیک‌ترین همسایه (متر؛
         نتیجه دوم جست‌وجوی k=2، خود نقطه حذف می‌شود)
    روش: PCA روی همسایگی کروی هر نقطه (KD-Tree + Radius Search)؛ ماتریس
    کوواریانس C = (1/n) * sum((p - mean)(p - mean)^T) و مقادیر ویژه با
    numpy.linalg.eigvalsh به‌ترتیب نزولی (lambda1 >= lambda2 >= lambda3 >= 0).
    مقادیر ویژه منفیِ ناشی از خطای گرد کردن به صفر محدود می‌شوند.
    آزمایش E6: سه شعاع R1 = 2.5*s0 ، R2 = 5*s0 ، R3 = 10*s0 با s0 = 0.2085 m.
    سه نوع ناحیه (صاف / لبه‌ای / نامنظم-پوشش گیاهی) بدون برچسب، فقط با
    محدوده‌های مکانی (باکس) که با مشاهده ابرنقطه انتخاب شده‌اند بررسی می‌شوند.
    خروجی‌ها (فایل ورودی فقط خوانده می‌شود و تغییری نمی‌کند):
      results/tables/ws4_features.csv     جدول ویژگی همه نقاط
      results/tables/ws4_sensitivity.csv  آمار حساسیت به شعاع (E6)
      results/tables/ws4_regions.csv      آمار باکس‌های سه نوع ناحیه
      results/tables/ws4_summary.json     خلاصه اجرا و پاسخ پرسش‌های بخش ۶
      results/figures/ws4_*.png           نقشه‌های رنگی و هیستوگرام‌ها
      results/figures/fig08_planarity_map.png          نقشه planarity در سه شعاع
      results/figures/fig09_surface_variation_map.png  نقشه surface variation در سه شعاع
      results/figures/fig10_point_density_map.png      نقشه تراکم (فاصله نزدیک‌ترین همسایه d1 و 1/d1)
    اجرای آزمایشی (pilot): پیش از محاسبه‌ی کامل ۱۷۰ هزار نقطه، همین فرمول‌ها
    روی ۵۰۰ نقطه‌ی نمونه با یک پیاده‌سازی مستقل و ساده (حلقه‌ی تک‌نقطه‌ای)
    مقایسه می‌شوند؛ همسایگی‌ها از کل ابر گرفته می‌شوند تا نتیجه دقیقاً با
    ردیف همان نقاط در اجرای کامل برابر باشد. اگر اختلاف از تلورانس بیشتر
    شود، اجرا همان‌جا متوقف می‌گردد.

Run (from the project root or from src/):
    python src/ws4_features.py

Notes (English)
---------------
* neighbor_count_rK = number of points inside the ball of radius rK
  INCLUDING the point itself. A point is valid when it has at least
  WS4_MIN_NEIGHBORS (= 3) neighbors besides itself (ball size >= 4);
  otherwise planarity / surface variation are NaN. This is the documented
  "points with fewer than three neighbors" rule.
* Surface variation is a curvature proxy, not an exact curvature.
* Radius search uses scipy.spatial.cKDTree (vectorised, multi-core);
  NN distance uses a literal k=2 query. Open3D reads the PLY and provides
  an independent cross-check of NN distances. scipy was added to
  requirements.txt for this step.
* A PILOT SELF-TEST runs first: 500 sampled centres are recomputed with a
  literal per-point implementation and compared against the vectorised path
  (NN distance, eigenvalues, planarity, surface variation). The full run
  only starts after every check passes.
* Point Density Indicator is reported in METERS (NN distance), not as
  points per square meter.
"""
import json
import sys
import time

import numpy as np
import pandas as pd
import open3d as o3d
from scipy.spatial import cKDTree

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import config as cfg

T0 = time.perf_counter()
RID = ["R1", "R2", "R3"]
TYPE_COLOR = {"smooth": "#2ca02c", "edge": "#d62728", "vegetation": "#9467bd"}


def log(msg):
    print(f"[{time.perf_counter() - T0:7.1f} s] {msg}", flush=True)


def load_cloud():
    path = cfg.STEP01_CLEAN
    if not path.exists():
        sys.exit(f"ERROR: input not found: {path} (run step01_check.py first)")
    pcd = o3d.io.read_point_cloud(str(path))
    if pcd.is_empty():
        sys.exit(f"ERROR: no points were read from {path}")
    pts = np.asarray(pcd.points)
    log(f"loaded {len(pts)} points from {path} (read-only, never modified)")
    return pcd, pts


def local_pca_eigenvalues(points, radius, chunk, indices=None):
    """Covariance eigenvalues (descending, clipped to >= 0) and ball size.

    For every point: radius search -> mean -> C = (1/n) sum (p-mean)(p-mean)^T
    -> numpy.linalg.eigvalsh -> descending sort. Computed in chunks with
    np.bincount, which is mathematically identical to the per-point formula.
    `indices` restricts the CENTRES to a subset (pilot self-test); the
    neighbourhoods still come from the FULL cloud, so the returned rows are
    identical to the corresponding rows of the full run.
    """
    tree = cKDTree(points)
    centers = points if indices is None else points[indices]
    n = len(centers)
    eig = np.full((n, 3), np.nan)
    ball = np.zeros(n, dtype=np.int64)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        nb = tree.query_ball_point(centers[s:e], radius, workers=-1,
                                   return_sorted=False)
        cnt = np.fromiter((len(b) for b in nb), dtype=np.int64, count=e - s)
        ball[s:e] = cnt
        flat = np.concatenate(nb)
        gid = np.repeat(np.arange(e - s, dtype=np.int64), cnt)
        xyz = points[flat]
        inv = 1.0 / cnt
        mean = np.stack(
            [np.bincount(gid, weights=xyz[:, k], minlength=e - s) * inv
             for k in range(3)], axis=1)
        # E[p p^T] - mean*mean^T is algebraically equal to the documented form
        C = np.empty((e - s, 3, 3))
        for a in range(3):
            for b in range(a, 3):
                second = np.bincount(gid, weights=xyz[:, a] * xyz[:, b],
                                     minlength=e - s) * inv
                C[:, a, b] = second - mean[:, a] * mean[:, b]
                C[:, b, a] = C[:, a, b]
        ev = np.linalg.eigvalsh(C)                     # ascending
        eig[s:e] = np.clip(ev[:, ::-1], 0.0, None)     # descending, clip fp noise
        if ((e // chunk) % 5 == 0) or (e == n):
            log(f"  r = {radius:g} m: PCA done for {e}/{n} points")
    return eig, ball


def features_from_eigen(eig, ball):
    """Planarity and surface variation with the documented NaN rules."""
    l1, l2, l3 = eig[:, 0], eig[:, 1], eig[:, 2]
    enough = (ball - 1) >= cfg.WS4_MIN_NEIGHBORS
    lsum = l1 + l2 + l3
    plan = np.divide(l2 - l3, l1, out=np.full_like(l1, np.nan),
                     where=enough & (l1 > cfg.WS4_EPS))
    sv = np.divide(l3, lsum, out=np.full_like(l1, np.nan),
                   where=enough & (lsum > cfg.WS4_EPS))
    return plan, sv


def dist_stats(v):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0, "mean": None, "median": None, "std": None,
                "p05": None, "p25": None, "p75": None, "p95": None}
    return {
        "n": int(v.size),
        "mean": float(np.mean(v)),
        "median": float(np.median(v)),
        "std": float(np.std(v, ddof=cfg.WS4_STD_DDOF)) if v.size > 1 else 0.0,
        "p05": float(np.percentile(v, 5)),
        "p25": float(np.percentile(v, 25)),
        "p75": float(np.percentile(v, 75)),
        "p95": float(np.percentile(v, 95)),
    }


# --------------------------- pilot self-test --------------------------------

def _max_abs_diff(a, b):
    """Max |a-b|; NaN == NaN counts as agreement, NaN vs finite = inf."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        return float("inf")
    fin_a, fin_b = np.isfinite(a), np.isfinite(b)
    if np.any(fin_a != fin_b):
        return float("inf")
    if not np.any(fin_a):
        return 0.0
    return float(np.abs(a[fin_a] - b[fin_b]).max())


def pilot_selftest(pts, radii, n_sample=500):
    """Small pilot run FIRST: verify the vectorised formulas on a few points
    against an independent literal per-point implementation.

    The KD-tree is built on the FULL cloud, only the centre points are
    sampled, so these are exactly the values the full run would produce for
    the same points. If any check fails the script aborts here, before time
    is spent on the complete 170k-point computation.
    """
    rng = np.random.default_rng(cfg.SEED)
    idx = np.sort(rng.choice(len(pts), size=min(n_sample, len(pts)),
                             replace=False))
    tree = cKDTree(pts)
    log(f"PILOT self-test: {len(idx)} sampled centres (seed={cfg.SEED}), "
        f"neighbourhoods from the full cloud")

    # NN distance: literal brute force vs k=2 query ---------------------------
    d_knn, _ = tree.query(pts[idx], k=2, workers=-1)
    nn_fast = d_knn[:, 1]                       # column 0 = the point itself
    nn_ref = np.empty(len(idx))
    for j, i in enumerate(idx):
        d2 = np.einsum("ij,ij->i", pts - pts[i], pts - pts[i])
        d2[i] = np.inf
        nn_ref[j] = np.sqrt(d2.min())
    err_nn = _max_abs_diff(nn_fast, nn_ref)
    log(f"  NN distance          : max|diff| = {err_nn:.3e} m")

    # PCA features: vectorised path vs literal formulas -----------------------
    tol_eig, tol_feat = 1e-7, 1e-9
    worst = {"eig": 0.0, "planarity": 0.0, "surface_variation": 0.0}
    for rname, r in zip(RID, radii):
        eig_v, ball_v = local_pca_eigenvalues(pts, r, cfg.WS4_CHUNK,
                                              indices=idx)
        plan_v, sv_v = features_from_eigen(eig_v, ball_v)
        eig_ref = np.full((len(idx), 3), np.nan)
        plan_ref = np.full(len(idx), np.nan)
        sv_ref = np.full(len(idx), np.nan)
        for j, i in enumerate(idx):
            nb = tree.query_ball_point(pts[i], r)
            q = pts[np.asarray(nb)]
            mu = q.mean(axis=0)
            C = ((q - mu).T @ (q - mu)) / len(q)   # documented (1/n) form
            ev = np.clip(np.sort(np.linalg.eigvalsh(C))[::-1], 0.0, None)
            eig_ref[j] = ev
            if len(nb) - 1 >= cfg.WS4_MIN_NEIGHBORS:
                if ev[0] > cfg.WS4_EPS:
                    plan_ref[j] = (ev[1] - ev[2]) / ev[0]
                if ev.sum() > cfg.WS4_EPS:
                    sv_ref[j] = ev[2] / ev.sum()
        e_eig = _max_abs_diff(eig_v, eig_ref)
        e_pla = _max_abs_diff(plan_v, plan_ref)
        e_sv = _max_abs_diff(sv_v, sv_ref)
        worst = {"eig": max(worst["eig"], e_eig),
                 "planarity": max(worst["planarity"], e_pla),
                 "surface_variation": max(worst["surface_variation"], e_sv)}
        log(f"  {rname} (r = {r:g} m): max|diff| eig = {e_eig:.3e}, "
            f"planarity = {e_pla:.3e}, SV = {e_sv:.3e}")

    ok = (err_nn <= 1e-9 and worst["eig"] <= tol_eig
          and worst["planarity"] <= tol_feat
          and worst["surface_variation"] <= tol_feat)
    if not ok:
        sys.exit("PILOT FAILED: vectorised results do not match the literal "
                 "reference implementation - full run aborted.")
    log("  PILOT PASSED - formulas verified, starting the full computation")


# ----------------------------- figures -------------------------------------

def feature_map(x, y, v, title, fname, cmap):
    fig, ax = plt.subplots(figsize=(8.5, 8), constrained_layout=True)
    lo, hi = np.nanpercentile(v, [cfg.MAP_PCTL_LO, cfg.MAP_PCTL_HI])
    sc = ax.scatter(x, y, c=v, s=cfg.MAP_POINT_SIZE, cmap=cmap,
                    vmin=lo, vmax=hi, rasterized=True, linewidths=0)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal")
    cb = fig.colorbar(sc, ax=ax, shrink=0.85)
    cb.set_label("value (colour clipped at p2-p98, NaN points hidden)",
                 fontsize=8)
    fig.savefig(fname, dpi=cfg.MAP_DPI)
    plt.close(fig)


def triptych(x, y, cols, titles, fname, cmap, suptitle):
    """One figure, three panels: the same feature at R1/R2/R3 with one
    SHARED colour scale, so the three radii are directly comparable."""
    vals = np.concatenate([c[np.isfinite(c)] for c in cols])
    lo, hi = np.percentile(vals, [cfg.MAP_PCTL_LO, cfg.MAP_PCTL_HI])
    fig, axes = plt.subplots(1, 3, figsize=(19, 6.4), constrained_layout=True)
    sc = None
    for ax_, c, t in zip(axes, cols, titles):
        sc = ax_.scatter(x, y, c=c, s=cfg.MAP_POINT_SIZE, cmap=cmap,
                         vmin=lo, vmax=hi, rasterized=True, linewidths=0)
        ax_.set_title(t, fontsize=11)
        ax_.set_xlabel("x [m]")
        ax_.set_aspect("equal")
    axes[0].set_ylabel("y [m]")
    cb = fig.colorbar(sc, ax=axes, shrink=0.85, pad=0.02)
    cb.set_label("shared colour scale (clipped at p2-p98, NaN points hidden)",
                 fontsize=8)
    fig.suptitle(suptitle, fontsize=13)
    fig.savefig(fname, dpi=cfg.MAP_DPI)
    plt.close(fig)


def density_figure(x, y, nn, fname):
    """fig10: point density indicator derived from the NN distance.
    Left: d1 in meters (smaller = denser). Right: 1/d1 (larger = denser)."""
    rho = np.divide(1.0, nn, out=np.full_like(nn, np.nan), where=nn > 0)
    panels = ((nn, "nearest-neighbour distance $d_1$ [m]\n(smaller = denser)"),
              (rho, "density indicator $1/d_1$ [1/m]\n(larger = denser)"))
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 6.4), constrained_layout=True)
    for ax_, (v, t) in zip(axes, panels):
        lo, hi = np.nanpercentile(v, [cfg.MAP_PCTL_LO, cfg.MAP_PCTL_HI])
        sc = ax_.scatter(x, y, c=v, s=cfg.MAP_POINT_SIZE, cmap="viridis",
                         vmin=lo, vmax=hi, rasterized=True, linewidths=0)
        ax_.set_title(t, fontsize=11)
        ax_.set_xlabel("x [m]")
        ax_.set_ylabel("y [m]")
        ax_.set_aspect("equal")
        cb = fig.colorbar(sc, ax=ax_, shrink=0.85)
        cb.set_label("clipped at p2-p98", fontsize=8)
    fig.suptitle("fig10 - Point Density Indicator from nearest-neighbour "
                 "distance (k = 2 query, second result)", fontsize=13)
    fig.savefig(fname, dpi=cfg.MAP_DPI)
    plt.close(fig)


def region_map(x, y, z, fname):
    fig, ax = plt.subplots(figsize=(9, 8.5), constrained_layout=True)
    ax.scatter(x, y, c=z, s=0.3, cmap="Greys_r", alpha=0.5,
               rasterized=True, linewidths=0)
    for rtype, boxes in cfg.WS4_REGION_BOXES.items():
        col = TYPE_COLOR[rtype]
        for bname, (x0, x1, y0, y1, _z0, _z1) in boxes.items():
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0,
                                   fill=False, ec=col, lw=1.8))
            ax.text((x0 + x1) / 2, (y0 + y1) / 2, bname.split("_")[0],
                    color=col, ha="center", va="center",
                    fontsize=10, fontweight="bold")
    handles = [plt.Line2D([0], [0], color=c, lw=2, label=t)
               for t, c in TYPE_COLOR.items()]
    ax.legend(handles=handles, loc="upper right", framealpha=0.9)
    ax.set_title("WS4 region boxes - top view (background: height)")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal")
    fig.savefig(fname, dpi=cfg.MAP_DPI)
    plt.close(fig)


def vertical_views(x, y, z, fname):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), constrained_layout=True)
    for ax_, (a, ax_name, lab) in zip(
            axes, ((x, "x", "x [m]"), (y, "y", "y [m]"))):
        ax_.scatter(a, z, s=0.3, c="0.55", rasterized=True, linewidths=0)
        for rtype, boxes in cfg.WS4_REGION_BOXES.items():
            col = TYPE_COLOR[rtype]
            for bname, (x0, x1, y0, y1, z0, z1) in boxes.items():
                a0, a1 = (x0, x1) if ax_name == "x" else (y0, y1)
                ax_.add_patch(Rectangle((a0, z0), a1 - a0, z1 - z0,
                                        fill=False, ec=col, lw=1.8))
        ax_.set_title(f"WS4 region boxes - {ax_name}-z vertical view")
        ax_.set_xlabel(lab)
        ax_.set_ylabel("z [m]")
        ax_.set_aspect("equal")
    handles = [plt.Line2D([0], [0], color=c, lw=2, label=t)
               for t, c in TYPE_COLOR.items()]
    axes[0].legend(handles=handles, loc="upper left", framealpha=0.9)
    fig.savefig(fname, dpi=cfg.MAP_DPI)
    plt.close(fig)


def hist_grid(pooled, feat_label, fname, bins):
    types = list(cfg.WS4_REGION_BOXES.keys())
    radii = [round(k * cfg.S0, 5) for k in cfg.WS4_RADIUS_FACTORS]
    fig, axes = plt.subplots(len(types), len(RID), figsize=(12, 10),
                             sharex=True, sharey="row", constrained_layout=True)
    for i, rt in enumerate(types):
        for j, rn in enumerate(RID):
            ax_ = axes[i, j]
            vals = pooled[rt][rn][feat_key_of(feat_label)]
            vals = vals[np.isfinite(vals)]
            ax_.hist(vals, bins=bins, density=True,
                     color=TYPE_COLOR[rt], alpha=0.75)
            if vals.size:
                ax_.axvline(np.median(vals), color="k", lw=1.2, ls="--")
            if i == 0:
                ax_.set_title(f"{rn} (r = {radii[j]:g} m)", fontsize=11)
            if j == 0:
                ax_.set_ylabel(f"{rt}\ndensity", fontsize=10)
            if i == len(types) - 1:
                ax_.set_xlabel(feat_label)
    fig.suptitle(f"{feat_label} distribution per region type and radius "
                 "(dashed line = median)", fontsize=12)
    fig.savefig(fname, dpi=cfg.MAP_DPI)
    plt.close(fig)


def feat_key_of(feat_label):
    return ("planarity" if feat_label.lower().startswith("plan")
            else "surface_variation")


def sensitivity_figure(rows, fname):
    r = [row["radius_m"] for row in rows]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    panels = (("planarity_median", "planarity_mean", "planarity_p05",
               "planarity_p95", "Planarity"),
              ("surface_variation_median", "surface_variation_mean",
               "surface_variation_p05", "surface_variation_p95",
               "Surface Variation"))
    for ax_, (med, mean, p05, p95, label) in zip(axes[:2], panels):
        ax_.fill_between(r, [row[p05] for row in rows],
                         [row[p95] for row in rows], alpha=0.2,
                         label="p05-p95")
        ax_.plot(r, [row[med] for row in rows], "o-", label="median")
        ax_.plot(r, [row[mean] for row in rows], "s--", label="mean")
        ax_.set_xscale("log")
        ax_.set_xticks(r)
        ax_.set_xticklabels([f"{v:g}" for v in r])
        ax_.minorticks_off()
        ax_.set_xlabel("radius [m]")
        ax_.set_ylabel(label)
        ax_.set_title(f"{label} vs neighbourhood radius (E6)")
        ax_.legend(fontsize=8)
    ax_ = axes[2]
    ax_.bar(range(len(r)), [row["mean_neighbor_count"] for row in rows],
            width=0.55, color="#1f77b4", alpha=0.8)
    ax_.set_xticks(range(len(r)))
    ax_.set_xticklabels([f"{v:g}" for v in r])
    ax_.set_xlabel("radius [m]")
    ax_.set_ylabel("mean ball size (points)")
    ax_.set_title("Mean neighbor count vs radius")
    fig.savefig(fname, dpi=cfg.MAP_DPI)
    plt.close(fig)


# ------------------------------- main ---------------------------------------

def main():
    for folder in (cfg.TABLE_DIR, cfg.FIG_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    pcd, pts = load_cloud()
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    n = len(pts)
    radii = [round(k * cfg.S0, 5) for k in cfg.WS4_RADIUS_FACTORS]
    log(f"radii from s0 = {cfg.S0} m: "
        + ", ".join(f"{rn}={rr:g} m" for rn, rr in zip(RID, radii)))

    # 0) pilot self-test: verify the formulas on a few points FIRST
    pilot_selftest(pts, radii)

    tree = cKDTree(pts)

    # 1) point density indicator: NN distance = 2nd result of a k=2 query
    log("nearest-neighbor distance (k=2 query, second result)")
    d_knn, _ = tree.query(pts, k=2, workers=-1)   # (distances, indices)
    nn = d_knn[:, 1]          # column 0 is the point itself (d = 0)
    nn_o3d = np.asarray(pcd.compute_nearest_neighbor_distance())
    diff = np.abs(nn - nn_o3d)
    log(f"  cross-check vs Open3D KD-tree: max|diff| = {diff.max():.3e} m, "
        f"mean|diff| = {diff.mean():.3e} m")

    # 2) E6: local PCA features for the three radii
    data = {"point_id": np.arange(n, dtype=np.int64),
            "x": x, "y": y, "z": z,
            "nearest_neighbor_distance_m": nn}
    sens_rows = []
    plan_store, sv_store, ball_store = {}, {}, {}
    for rname, factor, r in zip(RID, cfg.WS4_RADIUS_FACTORS, radii):
        log(f"local PCA features for {rname} (r = {r:g} m)")
        eig, ball = local_pca_eigenvalues(pts, r, cfg.WS4_CHUNK)
        plan, sv = features_from_eigen(eig, ball)
        plan_store[rname], sv_store[rname], ball_store[rname] = plan, sv, ball
        data[f"planarity_{rname.lower()}"] = plan
        data[f"surface_variation_{rname.lower()}"] = sv
        data[f"neighbor_count_{rname.lower()}"] = ball

        ps, ss = dist_stats(plan), dist_stats(sv)
        lt3 = int(np.sum((ball - 1) < cfg.WS4_MIN_NEIGHBORS))
        sens_rows.append({
            "radius_id": rname, "factor": factor, "radius_m": r,
            "points_total": n, "valid_points": ps["n"],
            "points_with_lt3_neighbors": lt3,
            "planarity_mean": ps["mean"], "planarity_median": ps["median"],
            "planarity_std": ps["std"], "planarity_p05": ps["p05"],
            "planarity_p95": ps["p95"],
            "surface_variation_mean": ss["mean"],
            "surface_variation_median": ss["median"],
            "surface_variation_std": ss["std"],
            "surface_variation_p05": ss["p05"],
            "surface_variation_p95": ss["p95"],
            "mean_neighbor_count": float(np.mean(ball)),
        })
        log(f"  {rname}: valid={ps['n']}, lt3_neighbors={lt3}, "
            f"mean_ball={sens_rows[-1]['mean_neighbor_count']:.1f}, "
            f"planarity_med={ps['median']:.3f}, SV_med={ss['median']:.4f}")

    feat_path = cfg.TABLE_DIR / "ws4_features.csv"
    pd.DataFrame(data).to_csv(feat_path, index=False,
                              float_format="%.6f", na_rep="NaN")
    log(f"wrote {feat_path}")

    sens_path = cfg.TABLE_DIR / "ws4_sensitivity.csv"
    pd.DataFrame(sens_rows).to_csv(sens_path, index=False,
                                   float_format="%.8f")
    log(f"wrote {sens_path}")

    # 3) region analysis (three types, multiple boxes each)
    log("region analysis")
    reg_rows, pooled = [], {}
    for rtype, boxes in cfg.WS4_REGION_BOXES.items():
        pooled[rtype] = {rn: {"planarity": [], "surface_variation": []}
                         for rn in RID}
        for bname, (x0, x1, y0, y1, z0, z1) in boxes.items():
            m = ((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
                 & (z >= z0) & (z <= z1))
            log(f"  {bname} ({rtype}): {int(m.sum())} points")
            for rname, r in zip(RID, radii):
                p_in, s_in = plan_store[rname][m], sv_store[rname][m]
                pooled[rtype][rname]["planarity"].append(p_in)
                pooled[rtype][rname]["surface_variation"].append(s_in)
                ps, ss = dist_stats(p_in), dist_stats(s_in)
                reg_rows.append({
                    "region_type": rtype, "region_id": bname,
                    "x_min": x0, "x_max": x1, "y_min": y0, "y_max": y1,
                    "z_min": z0, "z_max": z1, "n_points": int(m.sum()),
                    "radius_id": rname, "radius_m": r,
                    "n_valid": ps["n"],
                    "mean_neighbor_count": float(np.mean(ball_store[rname][m]))
                    if m.sum() else None,
                    "planarity_mean": ps["mean"],
                    "planarity_median": ps["median"],
                    "planarity_std": ps["std"],
                    "planarity_p05": ps["p05"], "planarity_p95": ps["p95"],
                    "surface_variation_mean": ss["mean"],
                    "surface_variation_median": ss["median"],
                    "surface_variation_std": ss["std"],
                    "surface_variation_p05": ss["p05"],
                    "surface_variation_p95": ss["p95"],
                })
    reg_path = cfg.TABLE_DIR / "ws4_regions.csv"
    pd.DataFrame(reg_rows).to_csv(reg_path, index=False, float_format="%.6f")
    log(f"wrote {reg_path}")

    # pooled statistics per region type (boxes of one type combined)
    pooled_stats = {}
    pooled_raw = {}
    for rt in pooled:
        pooled_stats[rt] = {}
        pooled_raw[rt] = {}
        for rn in RID:
            pooled_raw[rt][rn] = {
                "planarity": np.concatenate(pooled[rt][rn]["planarity"]),
                "surface_variation": np.concatenate(
                    pooled[rt][rn]["surface_variation"])}
            pooled_stats[rt][rn] = {
                "planarity": dist_stats(pooled_raw[rt][rn]["planarity"]),
                "surface_variation": dist_stats(
                    pooled_raw[rt][rn]["surface_variation"])}

    # 4) quantitative answers to the section-6 questions
    def spread(stats):
        return None if stats["p95"] is None else round(
            stats["p95"] - stats["p05"], 6)

    answers = {
        "q1_is_planarity_highest_on_smooth": {
            "evidence": "pooled planarity median per type and radius",
            "per_radius": {rn: {rt: pooled_stats[rt][rn]["planarity"]["median"]
                                for rt in pooled_stats} for rn in RID}},
        "q2_do_edge_features_change_with_radius": {
            "edge_planarity_median": [pooled_stats["edge"][rn]["planarity"]["median"]
                                      for rn in RID],
            "edge_planarity_p05_p95_spread": [spread(pooled_stats["edge"][rn]["planarity"])
                                              for rn in RID],
            "edge_sv_median": [pooled_stats["edge"][rn]["surface_variation"]["median"]
                               for rn in RID],
            "edge_sv_p05_p95_spread": [spread(pooled_stats["edge"][rn]["surface_variation"])
                                       for rn in RID]},
        "q3_is_surface_variation_highest_in_vegetation": {
            "evidence": "pooled surface variation median per type and radius",
            "per_radius": {rn: {rt: pooled_stats[rt][rn]["surface_variation"]["median"]
                                for rt in pooled_stats} for rn in RID}},
        "q4_do_larger_radii_smooth_the_features": {
            "global_planarity_p05_p95_spread": [
                spread(dist_stats(plan_store[rn])) for rn in RID],
            "global_planarity_std": [dist_stats(plan_store[rn])["std"]
                                     for rn in RID],
            "global_sv_p05_p95_spread": [
                spread(dist_stats(sv_store[rn])) for rn in RID],
            "global_sv_std": [dist_stats(sv_store[rn])["std"] for rn in RID],
            "per_type_planarity_p05_p95_spread": {
                rt: [spread(pooled_stats[rt][rn]["planarity"]) for rn in RID]
                for rt in pooled_stats}},
    }

    summary = {
        "step": "WS4 - geometric feature extraction",
        "input": {"file": "data/processed/step01_clean.ply",
                  "points": n, "unit": "meter", "read_only": True},
        "environment": {"python": sys.version.split()[0],
                        "open3d": o3d.__version__,
                        "numpy": np.__version__,
                        "pandas": pd.__version__,
                        "scipy": __import__("scipy").__version__},
        "parameters": {"s0_m": cfg.S0,
                       "radius_factors": list(cfg.WS4_RADIUS_FACTORS),
                       "radii_m": dict(zip(RID, radii)),
                       "min_neighbors_besides_center": cfg.WS4_MIN_NEIGHBORS,
                       "eps": cfg.WS4_EPS,
                       "covariance": "biased (1/n), eigenvalues descending",
                       "color_scale_percentiles": [cfg.MAP_PCTL_LO,
                                                   cfg.MAP_PCTL_HI]},
        "nearest_neighbor_distance_m": dist_stats(nn),
        "nn_cross_check_vs_open3d_max_abs_diff_m": float(diff.max()),
        "sensitivity": sens_rows,
        "region_boxes": cfg.WS4_REGION_BOXES,
        "pooled_region_stats": pooled_stats,
        "questions": answers,
        "wall_time_s": round(time.perf_counter() - T0, 1),
    }
    sum_path = cfg.TABLE_DIR / "ws4_summary.json"
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    log(f"wrote {sum_path}")

    # 5) figures
    log("writing feature maps")
    cmaps = {"planarity": "viridis", "surface_variation": "magma"}
    for rname, r in zip(RID, radii):
        for feat in ("planarity", "surface_variation"):
            feature_map(x, y, data[f"{feat}_{rname.lower()}"],
                        f"WS4 feature map - {feat.replace('_', ' ').title()}"
                        f" - {rname} (r = {r:g} m)",
                        cfg.FIG_DIR / f"ws4_map_{feat}_{rname.lower()}.png",
                        cmaps[feat])
    feature_map(x, y, nn,
                "WS4 feature map - Point Density Indicator "
                "(nearest-neighbor distance, m)",
                cfg.FIG_DIR / "ws4_map_point_density.png", "viridis")
    feature_map(x, y, ball_store["R2"].astype(float),
                "WS4 feature map - Neighbor Count - R2 (r = "
                f"{radii[1]:g} m, ball size incl. center)",
                cfg.FIG_DIR / "ws4_map_neighbor_count_r2.png", "viridis")
    region_map(x, y, z, cfg.FIG_DIR / "ws4_map_regions.png")
    vertical_views(x, y, z, cfg.FIG_DIR / "ws4_views_vertical.png")

    log("writing checklist maps (fig08-fig10)")
    triptych(x, y,
             [data[f"planarity_{rn.lower()}"] for rn in RID],
             [f"{rn} (r = {r:g} m)" for rn, r in zip(RID, radii)],
             cfg.FIG_DIR / "fig08_planarity_map.png", "viridis",
             "fig08 - Planarity map, three neighbourhood radii (E6)")
    triptych(x, y,
             [data[f"surface_variation_{rn.lower()}"] for rn in RID],
             [f"{rn} (r = {r:g} m)" for rn, r in zip(RID, radii)],
             cfg.FIG_DIR / "fig09_surface_variation_map.png", "magma",
             "fig09 - Surface Variation map, three neighbourhood radii (E6)")
    density_figure(x, y, nn, cfg.FIG_DIR / "fig10_point_density_map.png")

    log("writing region histograms")
    all_sv = np.concatenate([sv_store[rn] for rn in RID])
    sv_hi = float(min(0.5, max(1e-6, np.nanpercentile(all_sv, 99.5))))
    hist_grid(pooled_raw, "Planarity",
              cfg.FIG_DIR / "ws4_hist_planarity_regions.png",
              np.linspace(0.0, 1.0, 41))
    hist_grid(pooled_raw, "Surface Variation",
              cfg.FIG_DIR / "ws4_hist_surface_variation_regions.png",
              np.linspace(0.0, sv_hi, 45))
    sensitivity_figure(sens_rows,
                       cfg.FIG_DIR / "ws4_sensitivity_summary.png")

    log("console summary of the section-6 questions")
    for rn in RID:
        med = {rt: pooled_stats[rt][rn]["planarity"]["median"]
               for rt in pooled_stats}
        svm = {rt: pooled_stats[rt][rn]["surface_variation"]["median"]
               for rt in pooled_stats}
        log(f"  {rn}: planarity median S/E/V = "
            f"{med['smooth']:.3f} / {med['edge']:.3f} / {med['vegetation']:.3f}  | "
            f"SV median S/E/V = "
            f"{svm['smooth']:.4f} / {svm['edge']:.4f} / {svm['vegetation']:.4f}")
    log(f"WS4 finished in {time.perf_counter() - T0:.1f} s")


if __name__ == "__main__":
    main()
