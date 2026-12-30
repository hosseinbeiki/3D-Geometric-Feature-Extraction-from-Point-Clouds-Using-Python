"""Runs all experiment branches, selects candidates and writes one folder per step."""
import hashlib
import pickle
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
import steps as st
from common import (ROOT, add_colorbar, base_colors, colored, draw, folder, grid, load,
                    project, save_cloud, save_fig, scalar_rgb)

RED, GRAY = np.array([0.85, 0.1, 0.1]), np.array([0.65, 0.65, 0.65])


def mark(n, indices):
    rgb = np.tile(GRAY, (n, 1))
    rgb[indices] = RED
    return rgb


def decide(row):
    why = []
    if row.p95_error_m > C.MAX_P95_ERROR:
        why.append(f"voxel error {row.p95_error_m * 1000:.1f} mm")
    if row.spread_deg > C.MAX_SPREAD_DEG:
        why.append(f"unstable plane {row.spread_deg:.2f} deg")
    if row.angle_to_ref_deg > C.MAX_ANGLE_DEG:
        why.append(f"angle to reference {row.angle_to_ref_deg:.2f} deg")
    if row.offset_m > C.MAX_OFFSET:
        why.append(f"plane shift {row.offset_m * 1000:.1f} mm")
    return "; ".join(why)


def line_plot(df, x, ys, group, path, xlabel):
    fig, ax = grid(1, len(ys))
    for a, (col, label) in zip(ax[0], ys):
        for key, g in (df.groupby(group) if group else [(None, df)]):
            a.plot(g[x], g[col], "o-", label=f"{group} = {key}" if group else None)
        a.set(xlabel=xlabel, ylabel=label)
        a.grid(alpha=0.3)
        if group:
            a.legend(fontsize=8)
    save_fig(fig, path)


def cached(folder_path, name, compute):
    """Load a finished part, or compute and save it. An interrupted run continues here."""
    path = folder_path / f"{name}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    value = compute()
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(value))
    tmp.replace(path)
    return value


def ransac_part(clean, ref, q, s, v, vm, std, sid):
    runs, summary = [], []
    for k, tm in enumerate(C.THRESHOLDS, 1):
        eid = f"{sid}-T{k}"
        models, ratios, angles, offsets, times = [], [], [], [], []
        for seed in C.SEEDS:
            m, inl, dt = st.ransac(clean, tm * s, seed)
            models.append(m)
            ratios.append(len(inl) / len(clean.points))
            angles.append(st.angle(m[:3], ref[:3]))
            offsets.append(abs(m[:3] @ q + m[3]))
            times.append(dt)
            runs.append({"id": f"{eid}-R{seed}", "experiment": eid, "voxel_x_s": vm,
                         "std_ratio": std, "thr_x_s": tm, "threshold_m": tm * s,
                         "seed": seed, "iterations": C.RANSAC_ITER, "inliers": len(inl),
                         "outliers": len(clean.points) - len(inl), "inlier_ratio": ratios[-1],
                         "a": m[0], "b": m[1], "c": m[2], "d": m[3],
                         "angle_to_ref_deg": angles[-1], "offset_m": offsets[-1],
                         "runtime_s": dt})
        summary.append({"id": eid, "voxel_x_s": vm, "std_ratio": std, "thr_x_s": tm,
                        "points": len(clean.points), "p95_error_m": v["p95_error_m"],
                        "inlier_ratio": np.mean(ratios), "inlier_ratio_std": np.std(ratios),
                        "spread_deg": st.spread(models), "angle_to_ref_deg": np.mean(angles),
                        "offset_m": np.mean(offsets), "ransac_time_s": np.mean(times)})
    return runs, summary


def normal_part(base, s, i, vm):
    rows = []
    for rm in C.NORMAL_RADII:
        withn, dt = st.normals(base, rm * s)
        rows.append({"id": f"V{i}-N{rm}", "voxel_x_s": vm, "radius_x_s": rm,
                     "radius_m": rm * s, "max_nn": C.MAX_NN, "std_ratio": C.BASE_STD,
                     "points": len(base.points), "runtime_s": dt,
                     **st.normal_stats(withn, rm * s)})
    return rows


def feature_part(base, s, i, vm):
    rows = []
    for rm in C.FEATURE_RADII:
        t = time.perf_counter()
        f = st.features(base, rm * s)
        rows.append({"id": f"V{i}-F{rm}", "voxel_x_s": vm, "radius_x_s": rm,
                     "radius_m": rm * s, "std_ratio": C.BASE_STD,
                     "runtime_s": time.perf_counter() - t, **st.feature_summary(f)})
    return rows


def run():
    for value, values in [(C.BASE_VOXEL, C.VOXELS), (C.BASE_STD, C.SOR_STDS),
                          (C.BASE_THR, C.THRESHOLDS), (C.BASE_NORMAL, C.NORMAL_RADII),
                          (C.BASE_FEATURE, C.FEATURE_RADII)]:
        if value not in values:
            raise SystemExit(f"config.py: base value {value} must be one of {values}")
    start = time.time()
    d1, d2, d3 = folder("01_data"), folder("02_voxel"), folder("03_sor")
    d4, d5, d6 = folder("04_normals"), folder("05_ransac"), folder("06_features")
    raw, s, info = load()
    ref_pts, raw_rgb = np.asarray(raw.points), base_colors(raw)

    # 01 data and reference plane (best of all seeds on the raw cloud)
    pd.DataFrame([info]).to_csv(d1 / "data_info.csv", index=False)
    fig, ax = grid(1, 1)
    draw(ax[0, 0], ref_pts, raw_rgb, ref_pts, f"Raw cloud: {len(ref_pts):,} points")
    save_fig(fig, d1 / "raw.png")
    key = repr((info["sha256"], info["open3d"], C.VOXELS, C.SOR_NB, C.SOR_STDS, C.THRESHOLDS,
                C.RANSAC_ITER, C.SEEDS, C.NORMAL_RADII, C.FEATURE_RADII, C.MAX_NN,
                C.BASE_STD, C.BASE_THR, C.BASE_NORMAL, C.MIN_NN, C.ANGLE_THRESHOLD))
    cache = folder("_cache") / hashlib.sha256(key.encode()).hexdigest()[:12]
    cache.mkdir(exist_ok=True)
    raw_n = st.normals(raw, C.BASE_NORMAL * s)[0]     # RANSAC needs normals
    runs = cached(cache, "reference", lambda: [st.ransac(raw_n, C.BASE_THR * s, seed)
                                               for seed in C.SEEDS])
    ref, ref_inl, _ = max(runs, key=lambda r: len(r[1]))
    q = ref_pts[ref_inl].mean(0)
    q = q - (ref[:3] @ q + ref[3]) * ref[:3]          # fixed point on the reference plane

    V, S, N, R, A, F, clouds, maps = [], [], [], [], [], [], {}, {}
    for i, vm in enumerate(C.VOXELS, 1):
        print(f"[{i}/{len(C.VOXELS)}] voxel {vm}s ...", flush=True)
        down, dt = st.voxel(raw, vm * s)
        save_cloud(d2 / f"V{i}.ply", down)
        v = cached(cache, f"V{i}", lambda: {"id": f"V{i}", "voxel_x_s": vm, "voxel_m": vm * s,
                                            **st.voxel_stats(raw, down, dt)})
        V.append(v)
        clouds[vm] = {"down": down}
        for j, std in enumerate(C.SOR_STDS, 1):
            sid = f"V{i}-S{j}"
            clean, removed, dt = st.sor(down, std)
            clean = st.normals(clean, C.BASE_NORMAL * s)[0]   # used by the angle limit
            save_cloud(d3 / f"{sid}_clean.ply", clean)
            save_cloud(d3 / f"{sid}_removed.ply", removed)
            clouds[vm][std] = (clean, removed)
            S.append(cached(cache, f"{sid}-sor", lambda: {
                "id": sid, "voxel_x_s": vm, "std_ratio": std, "nb_neighbors": C.SOR_NB,
                "input_points": len(down.points), "kept": len(clean.points),
                "removed": len(removed.points),
                "removed_pct": 100 * len(removed.points) / len(down.points), "runtime_s": dt}))
            print(f"    RANSAC {sid}", flush=True)
            runs_part, summary_part = cached(cache, f"{sid}-ransac", lambda: ransac_part(
                clean, ref, q, s, v, vm, std, sid))
            R += runs_part
            A += summary_part
        base = clouds[vm][C.BASE_STD][0]
        print("    normals and features", flush=True)
        N += cached(cache, f"V{i}-normals", lambda: normal_part(base, s, i, vm))
        F += cached(cache, f"V{i}-features", lambda: feature_part(base, s, i, vm))

    base = clouds[C.BASE_VOXEL][C.BASE_STD][0]
    for rm in C.NORMAL_RADII:
        maps["n", rm] = st.normals(base, rm * s)[0]
    for rm in C.FEATURE_RADII:
        maps["f", rm] = st.features(base, rm * s)

    V, S, N = pd.DataFrame(V), pd.DataFrame(S), pd.DataFrame(N)
    R, A, F = pd.DataFrame(R), pd.DataFrame(A), pd.DataFrame(F)

    # selection: reject, then fewest points, then smallest threshold
    A["reject_reason"] = A.apply(decide, axis=1)
    A["decision"] = np.where(A.reject_reason == "", "accepted", "rejected")
    ranked = A[A.decision == "accepted"].sort_values(
        ["points", "thr_x_s", "spread_deg"]).copy()
    A["rank"] = A.id.map({eid: n for n, eid in enumerate(ranked.id, 1)}).astype("Int64")
    top = ranked.head(C.TOP_N).copy()
    top.insert(0, "rank", range(1, len(top) + 1))
    top["why"] = [f"passes all limits; {r.points:,} points; threshold {r.thr_x_s}s; "
                  f"spread {r.spread_deg:.2f} deg; shift {r.offset_m * 1000:.1f} mm"
                  for r in top.itertuples()]

    # ---- tables ----
    V.to_csv(d2 / "voxel_results.csv", index=False)
    S.to_csv(d3 / "sor_results.csv", index=False)
    N.to_csv(d4 / "normal_results.csv", index=False)
    R.to_csv(d5 / "ransac_runs.csv", index=False)
    A.to_csv(d5 / "ransac_summary.csv", index=False)
    F.to_csv(d6 / "feature_results.csv", index=False)
    ref_row = pd.DataFrame([{**info, "ref_a": ref[0], "ref_b": ref[1], "ref_c": ref[2],
                             "ref_d": ref[3], "ref_thr_x_s": C.BASE_THR}])
    with pd.ExcelWriter(ROOT / "experiments.xlsx") as x:
        for name, df in [("Info", ref_row), ("Voxel_Results", V), ("SOR_Results", S),
                         ("Normal_Results", N), ("RANSAC_Results", R),
                         ("Feature_Results", F), ("All_Experiments", A),
                         ("Best_Configurations", top)]:
            df.to_excel(x, sheet_name=name, index=False)

    print("drawing images ...", flush=True)
    # ---- 02 voxel images ----
    cols = int(np.ceil((len(C.VOXELS) + 1) / 2))
    fig, ax = grid(2, cols)
    for a in ax.flat:
        a.axis("off")
    draw(ax.flat[0], ref_pts, raw_rgb, ref_pts, f"Raw: {len(ref_pts):,} points")
    for a, vm in zip(ax.flat[1:], C.VOXELS):
        p = clouds[vm]["down"]
        draw(a, np.asarray(p.points), base_colors(p), ref_pts,
             f"Voxel {vm}s = {vm * s * 1000:.1f} mm: {len(p.points):,} points")
    save_fig(fig, d2 / "voxel_comparison.png")
    line_plot(V.assign(mm=V.p95_error_m * 1000), "voxel_x_s",
              [("final_points", "points"), ("reduction_pct", "reduction (%)"),
               ("mm", "95th percentile error (mm)")], None, d2 / "voxel_plots.png",
              "voxel size (x s)")

    # ---- 03 SOR: before / after / removed, only std changes ----
    down = clouds[C.BASE_VOXEL]["down"]
    fig, ax = grid(len(C.SOR_STDS), 3)
    for row, std in zip(ax, C.SOR_STDS):
        clean, removed = clouds[C.BASE_VOXEL][std]
        draw(row[0], np.asarray(down.points), base_colors(down), ref_pts,
             f"Before: {len(down.points):,}")
        draw(row[1], np.asarray(clean.points), base_colors(clean), ref_pts,
             f"After (std={std}): {len(clean.points):,}")
        both = np.vstack([np.asarray(clean.points), np.asarray(removed.points)])
        draw(row[2], both, mark(len(both), np.arange(len(clean.points), len(both))), ref_pts,
             f"Removed (red): {len(removed.points):,}")
    fig.suptitle(f"SOR at voxel {C.BASE_VOXEL}s")
    save_fig(fig, d3 / "sor_before_after.png")
    line_plot(S, "voxel_x_s", [("removed_pct", "removed (%)")], "std_ratio",
              d3 / "sor_plot.png", "voxel size (x s)")

    # ---- 04 normals: whole scene (color = direction) and a close view with arrows ----
    fig, ax = grid(2, len(C.NORMAL_RADII))
    any_pts = np.asarray(maps["n", C.BASE_NORMAL].points)
    focus = q if C.INPUT_FILE else any_pts[np.argmin(np.linalg.norm(any_pts - any_pts.mean(0), axis=1))]
    for j, rm in enumerate(C.NORMAL_RADII):
        p = maps["n", rm]
        pts, nrm = np.asarray(p.points), np.asarray(p.normals)
        draw(ax[0, j], pts, np.abs(nrm), ref_pts, f"Normal radius {rm}s (color = direction)")
        near = np.linalg.norm(pts - focus, axis=1) < 60 * s
        a = ax[1, j]
        draw(a, pts[near], GRAY * 0.6, pts[near], "Close view with normals", size=5)
        center = (pts[near].min(0) + pts[near].max(0)) / 2
        sel = np.where(near)[0][::6]
        x0, y0, _ = project(pts[sel], center)
        x1, y1, _ = project(pts[sel] + nrm[sel] * 8 * s, center)
        a.plot(np.vstack([x0, x1]), np.vstack([y0, y1]), color="tab:blue", lw=0.6)
    save_fig(fig, d4 / "normals_comparison.png")
    line_plot(N, "voxel_x_s", [("mean_neighbor_angle_deg", "angle between neighbors (deg)"),
                               ("mean_points_in_radius", "points inside radius")],
              "radius_x_s", d4 / "normal_plots.png", "voxel size (x s)")

    # ---- 05 RANSAC: effect of threshold, and the top candidates ----
    def plane_panel(a, vm, std, tm, title):
        clean = clouds[vm][std][0]
        _, inl, _ = st.ransac(clean, tm * s, C.SEEDS[0])
        draw(a, np.asarray(clean.points), mark(len(clean.points), inl), ref_pts,
             f"{title}: {100 * len(inl) / len(clean.points):.1f}% inliers")

    cols = int(np.ceil(len(C.THRESHOLDS) / 2))
    fig, ax = grid(2, cols)
    for a in ax.flat:
        a.axis("off")
    for a, tm in zip(ax.flat, C.THRESHOLDS):
        plane_panel(a, C.BASE_VOXEL, C.BASE_STD, tm, f"T = {tm}s")
    fig.suptitle(f"Plane (red) at voxel {C.BASE_VOXEL}s, std {C.BASE_STD}")
    save_fig(fig, d5 / "threshold_comparison.png")
    if len(top):
        fig, ax = grid(1, len(top))
        for a, r in zip(ax[0], top.itertuples()):
            plane_panel(a, r.voxel_x_s, r.std_ratio, r.thr_x_s, f"#{r.rank} {r.id}")
        save_fig(fig, d5 / "top_candidates.png")
    one = A[(A.voxel_x_s == C.BASE_VOXEL) & (A.std_ratio == C.BASE_STD)]
    line_plot(one, "thr_x_s", [("inlier_ratio", "inlier ratio"),
                               ("angle_to_ref_deg", "angle to reference (deg)"),
                               ("spread_deg", "spread over seeds (deg)")],
              None, d5 / "threshold_sensitivity.png", "distance threshold (x s)")

    # ---- 06 feature maps: one color scale per feature ----
    pts = np.asarray(clouds[C.BASE_VOXEL][C.BASE_STD][0].points)
    for name in st.FEATURES[:3]:
        lo, hi = np.nanpercentile(maps["f", C.BASE_FEATURE][name], [2, 98])
        fig, ax = grid(1, len(C.FEATURE_RADII))
        for a, rm in zip(ax[0], C.FEATURE_RADII):
            draw(a, pts, scalar_rgb(maps["f", rm][name].to_numpy(), lo, hi), ref_pts,
                 f"{name}, radius {rm}s")
        add_colorbar(fig, ax[0], lo, hi)
        save_fig(fig, d6 / f"{name}_radius_comparison.png")
    line_plot(F, "voxel_x_s", [(f"{n}_mean", f"mean {n}") for n in st.FEATURES[:3]],
              "radius_x_s", d6 / "feature_plots.png", "voxel size (x s)")

    print(f"\nDone in {time.time() - start:.0f} s. "
          f"Accepted: {int((A.decision == 'accepted').sum())} of {len(A)}")
    if len(top):
        print(top[["rank", "id", "voxel_x_s", "std_ratio", "thr_x_s", "points",
                   "spread_deg", "angle_to_ref_deg", "offset_m"]].to_string(index=False))
    else:
        print("No combination passed. Read reject_reason in the All_Experiments sheet "
              "and discuss the limits or values as a group.")
