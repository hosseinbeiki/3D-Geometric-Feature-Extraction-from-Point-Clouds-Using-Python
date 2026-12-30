"""Final run with the settings the group chose."""
import numpy as np
import pandas as pd

import config as C
import steps as st
from common import (ROOT, add_colorbar, base_colors, colored, draw, folder, grid, load,
                    save_cloud, save_fig, scalar_rgb)
from experiments import GRAY, mark


def run(experiment, normal_r, feature_r, reason):
    table = ROOT / "experiments.xlsx"
    if not table.exists():
        raise SystemExit("Run 'python main.py experiments' first.")
    A = pd.read_excel(table, sheet_name="All_Experiments")
    hit = A[A.id == experiment]
    if hit.empty:
        raise SystemExit(f"Unknown id {experiment}. Use an id like V3-S2-T2 from All_Experiments.")
    row = hit.iloc[0]
    if row.decision != "accepted":
        print(f"WARNING: {experiment} was rejected: {row.reject_reason}")
    out = folder("07_final")
    raw, s, info = load()
    vm, std, tm = float(row.voxel_x_s), float(row.std_ratio), float(row.thr_x_s)

    down, _ = st.voxel(raw, vm * s)                      # 2 voxel
    clean, removed, _ = st.sor(down, std)                # 3 SOR
    clean, _ = st.normals(clean, normal_r * s)           # 4 normals
    m, inl, _ = st.ransac(clean, tm * s, C.SEEDS[0])     # 5 plane
    plane = clean.select_by_index(inl)
    rest = clean.select_by_index(inl, invert=True)
    f = st.features(clean, feature_r * s)                # 6 features, whole clean cloud
    f["is_plane_inlier"] = np.isin(np.arange(len(clean.points)), inl).astype(int)

    for name, cloud in [("final_cloud_with_normals", clean), ("voxel", down),
                        ("removed", removed), ("plane_inliers", plane),
                        ("plane_outliers", rest)]:
        save_cloud(out / f"{name}.ply", cloud)
    xyz = pd.DataFrame(np.asarray(clean.points), columns=list("xyz"))
    nrm = pd.DataFrame(np.asarray(clean.normals), columns=["nx", "ny", "nz"])
    pd.concat([xyz, nrm, f], axis=1).to_csv(out / "feature_table.csv", index=False)

    ref_pts, pts = np.asarray(raw.points), np.asarray(clean.points)
    fig, ax = grid(2, 3)
    draw(ax[0, 0], ref_pts, base_colors(raw), ref_pts, f"1) Raw: {len(ref_pts):,}")
    draw(ax[0, 1], np.asarray(down.points), base_colors(down), ref_pts,
         f"2) Voxel {vm:g}s: {len(down.points):,}")
    both = np.vstack([pts, np.asarray(removed.points)])
    draw(ax[0, 2], both, mark(len(both), np.arange(len(pts), len(both))), ref_pts,
         f"3) SOR removed (red): {len(removed.points):,}")
    draw(ax[1, 0], pts, np.abs(np.asarray(clean.normals)), ref_pts, "4) Normals (color)")
    draw(ax[1, 1], pts, mark(len(pts), inl), ref_pts,
         f"5) Plane (red): {100 * len(inl) / len(pts):.1f}%")
    draw(ax[1, 2], pts, scalar_rgb(f.planarity.to_numpy(), 0, 1), ref_pts, "6) Planarity")
    add_colorbar(fig, ax[1, 2], 0, 1)
    save_fig(fig, out / "pipeline_summary.png")

    for name in st.FEATURES:
        v = f[name].to_numpy()
        lo, hi = np.nanpercentile(v, [2, 98])
        rgb = scalar_rgb(v, lo, hi)
        save_cloud(out / f"featuremap_{name}.ply", colored(clean, rgb))
        fig, ax = grid(1, 1)
        draw(ax[0, 0], pts, rgb, ref_pts, name)
        add_colorbar(fig, ax[0, 0], lo, hi)
        save_fig(fig, out / f"featuremap_{name}.png")
    save_cloud(out / "plane_colored.ply", colored(clean, mark(len(pts), inl)))

    # radius check on the chosen cloud (the experiment branches used a fixed SOR value)
    check = []
    for rm in sorted(set(C.NORMAL_RADII) | set(C.FEATURE_RADII)):
        withn, _ = st.normals(clean, rm * s)
        check.append({"radius_x_s": rm, **st.normal_stats(withn, rm * s),
                      **st.feature_summary(st.features(clean, rm * s))})
    check = pd.DataFrame(check)

    res = {**info, "experiment": experiment, "reason_for_choice": reason,
           "voxel_m": vm * s, "std_ratio": std, "threshold_m": tm * s,
           "normal_radius_m": normal_r * s, "feature_radius_m": feature_r * s,
           "max_nn": C.MAX_NN, "min_nn": C.MIN_NN,
           "angle_threshold_deg": C.ANGLE_THRESHOLD, "seed": C.SEEDS[0], "voxel_points": len(down.points),
           "clean_points": len(pts), "removed": len(removed.points), "a": m[0], "b": m[1],
           "c": m[2], "d": m[3], "inliers": len(inl), "outliers": len(pts) - len(inl),
           "inlier_ratio": len(inl) / len(pts)}
    res = pd.DataFrame(list(res.items()), columns=["item", "value"])
    res.to_csv(out / "final_run.csv", index=False, encoding="utf-8-sig")
    check.to_csv(out / "radius_check.csv", index=False)
    with pd.ExcelWriter(table, engine="openpyxl", mode="a", if_sheet_exists="replace") as x:
        res.to_excel(x, sheet_name="Final_Run", index=False)
    print(f"Plane: {m[0]:.4f}x + {m[1]:.4f}y + {m[2]:.4f}z + {m[3]:.4f} = 0")
    print(f"Inliers: {len(inl):,} of {len(pts):,}. Results are in {out}")
