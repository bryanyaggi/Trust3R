#!/usr/bin/env python3
"""Collect eval/reproduce_offroad.sh outputs into the report's Table 2 and Table 4 and compare with the published values.

Each cell prints as  reproduced (published)  and is marked "!" when the two differ by more than the tolerance:
2 units in the last published digit (0.002 for three decimals, 0.02 for NLL). The same checkpoint gives MAE
1.64366 on one GPU and 1.64355 on another, so the last digit can move with hardware and library versions.

Usage: python eval/offroad_tables.py --out_dir eval_out/offroad [--tables 2 4]
"""
import argparse
import csv
import json
import os.path as osp

NAMES = {
    "mast3r_conf": "MASt3R confidence",
    "released": "Trust3R released",
    "1a": "xyz, 2 epochs",
    "1a_4ep": "xyz, 4 epochs",
    "2Rk": "zxy reset all, 2 epochs",
    "2Rk_4ep": "zxy reset all, 4 epochs",
    "2Rk_releasedGR": "released GR + zxy head, 2 epochs",
    "2Rk_4ep_releasedGR": "released GR + zxy head, 4 epochs",
}
# Published values. Columns: (key, decimals).
T2_COLS = [("AURC", 3), ("AUSE", 3), ("rho", 3), ("MAE", 3), ("RMSE", 3), ("NLL", 2), ("seam", 3)]
TABLE2 = {  # RELLIS-3D test
    "mast3r_conf": [1.265, 0.689, 0.372, 1.718, 3.024, None, 0.000],
    "released": [1.150, 0.557, 0.430, 1.745, 3.044, 10.97, 0.554],
    "1a": [0.649, 0.287, 0.497, 1.327, 2.601, -0.99, 0.166],
    "1a_4ep": [0.557, 0.208, 0.575, 1.289, 2.530, -0.92, 0.125],
    "2Rk": [0.669, 0.307, 0.535, 1.327, 2.601, -1.12, 0.006],
    "2Rk_4ep": [0.554, 0.205, 0.593, 1.289, 2.530, -0.94, 0.014],
}
T4_COLS = [("AUSE", 3), ("rho", 3), ("MAE", 3), ("seam", 3)]
TABLE4 = {  # KITTI | TartanDrive 2.0
    "mast3r_conf": ([0.518, 0.451, 1.611, 0.003], [4.051, 0.200, 8.514, 0.004]),
    "released": ([0.440, 0.448, 1.644, 0.172], [2.458, 0.444, 8.500, 0.664]),
    "2Rk": ([0.351, 0.556, 1.726, 0.007], [2.961, 0.444, 9.395, 0.008]),
    "2Rk_4ep": ([0.478, 0.463, 1.881, 0.010], [2.462, 0.546, 9.664, 0.014]),
    "2Rk_releasedGR": ([0.387, 0.517, 1.644, 0.007], [2.913, 0.379, 8.500, 0.008]),
    "2Rk_4ep_releasedGR": ([0.450, 0.393, 1.644, 0.010], [2.179, 0.520, 8.500, 0.014]),
}


def first_row(path):
    if not osp.isfile(path):
        return {}
    with open(path) as f:
        return next(csv.DictReader(f), {})


def load(out_dir, ds, row):
    d = osp.join(out_dir, ds, row)
    t1, t2, t3 = (first_row(osp.join(d, f)) for f in ("table1_uq.csv", "table2_recon.csv", "table3_nll.csv"))
    v = {"AURC": t1.get("AURC"), "AUSE": t1.get("AUSE"), "rho": t1.get("SpearmanRho"),
         "MAE": t2.get("MAE3D"), "RMSE": t2.get("RMSE3D"), "NLL": t3.get("NLL")}
    v = {k: float(x) if x not in (None, "") else None for k, x in v.items()}
    seam = osp.join(d, "seam", "metrics.json")
    v["seam"] = json.load(open(seam))["seam"]["pair_p2p_median"] if osp.isfile(seam) else None
    return v


def cell(got, pub, dec):
    if pub is None:
        return "--", False
    if got is None:
        return f"missing ({pub:.{dec}f})", True
    bad = abs(got - pub) > 2 * 10 ** -dec + 1e-9
    return f"{got:.{dec}f} ({pub:.{dec}f}){'!' if bad else ''}", bad


def print_table(title, cols, rows):
    """rows: list of (name, [(got, pub, dec), ...])."""
    print(f"\n{title}")
    cells = [[cell(g, p, d) for g, p, d in vals] for _, vals in rows]
    widths = [max(len(c[i][0]) for c in cells + [[(h, 0) for h in cols]]) for i in range(len(cols))]
    name_w = max(len(n) for n, _ in rows)
    print(" | ".join([" " * name_w] + [h.rjust(w) for h, w in zip(cols, widths)]))
    n_bad = 0
    for (name, _), cs in zip(rows, cells):
        print(" | ".join([name.ljust(name_w)] + [c[0].rjust(w) for c, w in zip(cs, widths)]))
        n_bad += sum(c[1] for c in cs)
    return n_bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", default="eval_out/offroad")
    ap.add_argument("--tables", nargs="+", default=["2", "4"])
    args = ap.parse_args()
    n_bad = 0
    if "2" in args.tables:
        rows = []
        for r, pub in TABLE2.items():
            v = load(args.out_dir, "rellis", r)
            rows.append((NAMES[r], [(v[k], p, d) for (k, d), p in zip(T2_COLS, pub)]))
        n_bad += print_table("Table 2: RELLIS-3D test, reproduced (published)", [k for k, _ in T2_COLS], rows)
    if "4" in args.tables:
        for i, (ds, label) in enumerate((("kitti", "KITTI"), ("tartandrive", "TartanDrive 2.0"))):
            rows = []
            for r, pubs in TABLE4.items():
                v = load(args.out_dir, ds, r)
                rows.append((NAMES[r], [(v[k], p, d) for (k, d), p in zip(T4_COLS, pubs[i])]))
            n_bad += print_table(f"Table 4: {label}, reproduced (published)", [k for k, _ in T4_COLS], rows)
    print(f"\n{n_bad} cell(s) outside tolerance (marked !)" if n_bad else "\nall cells within tolerance")
    raise SystemExit(1 if n_bad else 0)


if __name__ == "__main__":
    main()
