"""Group 8 point cloud project.

  python main.py experiments
  python main.py final --id V3-S2-T2 --normal 20 --feature 20 --reason "why we chose it"
  python main.py show results/07_final/plane_colored.ply
"""
import argparse


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("experiments")
    f = sub.add_parser("final")
    f.add_argument("--id", required=True)
    f.add_argument("--normal", type=float, required=True, help="radius, x s")
    f.add_argument("--feature", type=float, required=True, help="radius, x s")
    f.add_argument("--reason", required=True)
    s = sub.add_parser("show")
    s.add_argument("file")
    a = p.parse_args()
    if a.cmd == "experiments":
        import experiments
        experiments.run()
    elif a.cmd == "final":
        import final
        final.run(a.id, a.normal, a.feature, a.reason)
    else:
        import open3d as o3d
        cloud = o3d.io.read_point_cloud(a.file)
        if cloud.is_empty():
            raise SystemExit(f"Could not read {a.file}")
        o3d.visualization.draw_geometries([cloud])


if __name__ == "__main__":
    main()
