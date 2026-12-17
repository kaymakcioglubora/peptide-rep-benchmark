#!/usr/bin/env python3
"""Join every measurement into one table, and plot accuracy against confidence.

Inputs   results/confidence.csv      (06)
         results/geometry.csv        (09)
         results/validity.csv        (10)
         results/atom_map_check.csv  (07)
         runs/predictions/*/run.meta (provenance)
Outputs  results/summary.csv                          one row per prediction
         results/summary_by_complex.csv               median per arm, across seeds
         results/figures/accuracy_vs_confidence.png

The join key is (pdb_id, arm, seed, model). All four are needed: one complex
now has up to five runs per arm, and joining without the seed would merge five
different predictions into one row, last-writer-wins, and look clean doing it.
"""

import csv
import glob
import os

import matplotlib
matplotlib.use("Agg")                  # no display on a cluster node
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import _runid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(RESULTS, "figures")
PRED = os.path.join(ROOT, "runs", "predictions")

# --- palette -------------------------------------------------------------
# Categorical slots 1 and 2 of the validated default palette. Two slots only:
# this is a scatter, so the all-pairs rule applies and the first three slots
# are what clear it. Validated light-mode, all pairs: CVD dE 26.6, normal 35.2.
# Orange sits at 2.88:1 on white, a contrast WARN -- discharged by the legend,
# the direct labels, and summary.csv serving as the table view.
ARM_COLOUR = {"chain": "#257de0", "ligand": "#f47230"}
ARM_LABEL = {"chain": "peptide as protein chain",
             "ligand": "peptide as ligand SMILES"}
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"

# Columns of summary.csv, grouped by the script that produced them.
COLUMNS = [
    ("key", ["pdb_id", "arm", "seed", "model", "seen_unseen", "peptide_len"]),
    ("confidence (06)", ["confidence_score", "iptm", "complex_iplddt",
                         "complex_ipde"]),
    ("geometry (09)", ["peptide_rmsd_bb", "peptide_rmsd_all", "rmsd_reversed",
                       "reversed", "dockq", "fnat", "irms", "lrms",
                       "contact_jaccard", "contact_precision", "contact_recall",
                       "receptor_ca_rmsd", "unk_receptor"]),
    ("validity (10)", ["pb_valid", "n_failed", "failed"]),
    ("map gate (07)", ["map_ok"]),
    ("provenance", ["gpu", "boltz", "peak_vram_mib"]),
]
FLAT = [c for _group, cols in COLUMNS for c in cols]


def _as_int(x):
    """Sort seeds numerically: '10' must follow '9', not precede it."""
    try:
        return int(x)
    except (TypeError, ValueError):
        return -1


def _as_float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def median(values):
    """Median of the parseable values, or None if there are none.

    Median, not mean: a single catastrophic run (8TXF's 32 A in the PoC)
    should not drag an arm's summary with it. The per-seed rows are all in
    summary.csv for anyone who wants the spread.
    """
    nums = sorted(v for v in (_as_float(x) for x in values) if v is not None)
    if not nums:
        return None
    mid = len(nums) // 2
    return nums[mid] if len(nums) % 2 else (nums[mid - 1] + nums[mid]) / 2.0


def read_csv(name, key_model=True):
    """{(pdb, arm, seed, model): row}, or {(pdb, model): row} arm-less."""
    path = os.path.join(RESULTS, name)
    if not os.path.exists(path):
        return {}
    out = {}
    with open(path, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if key_model:
                out[(row["pdb_id"], row["arm"], row.get("seed", ""),
                     row.get("model", "0"))] = row
            else:
                out[(row["pdb_id"], row.get("model", "0"))] = row
    return out


def read_meta():
    """Per-run provenance from run.meta, keyed the same way."""
    out = {}
    for path in glob.glob(os.path.join(PRED, "*", "run.meta")):
        meta = {}
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                parts = line.rstrip("\n").split(None, 1)
                if len(parts) == 2:
                    meta[parts[0]] = parts[1].strip()
        parsed = _runid.parse(os.path.basename(os.path.dirname(path)))
        if parsed:
            pdb, arm, seed = parsed
            out[(pdb, arm, meta.get("seed", seed), "0")] = meta
    return out


def build():
    conf = read_csv("confidence.csv")
    geom = read_csv("geometry.csv")
    valid = read_csv("validity.csv")
    amap = read_csv("atom_map_check.csv", key_model=False)   # ligand arm only
    meta = read_meta()

    rows = []
    for key in sorted(set(conf) | set(geom) | set(valid)):
        pdb, arm, seed, model = key
        merged = {}
        for src in (conf.get(key, {}), geom.get(key, {}), valid.get(key, {}),
                    meta.get(key, {})):
            merged.update({k: v for k, v in src.items() if v != ""})
        if arm == "ligand":
            merged.update(amap.get((pdb, model), {}))
        else:
            # The chain arm never passes through atom_maps.json, so the gate
            # does not apply to it. Blank, not 0, which would read as "failed".
            merged["map_ok"] = ""
        rows.append({c: merged.get(c, "") for c in FLAT})
    return rows


def write_table(rows):
    csv_path = os.path.join(RESULTS, "summary.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FLAT, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # Group by (complex, arm) ACROSS SEEDS. Keying on (pdb, arm) alone would
    # keep whichever seed was written last and silently drop the rest -- the
    # table would look clean and describe one run out of five.
    by = {}
    for r in rows:
        by.setdefault(r["pdb_id"], {}).setdefault(r["arm"], []).append(r)

    # Describe the run from the data, never hardcoded. This header once read
    # "10 complexes, seed 42, Tesla T4"; that stopped being true the moment
    # the study grew, and nothing in the file would have flagged it.
    seeds = sorted({r["seed"] for r in rows if r["seed"]}, key=_as_int)
    gpus = sorted({r["gpu"] for r in rows if r["gpu"]})
    boltz = sorted({r["boltz"] for r in rows if r["boltz"]})

    # Per-complex view: one row per (complex, arm), medians across seeds.
    # This is NOT a redundant view of summary.csv above -- that file is one
    # row per PREDICTION (1230 of them) and contains no cross-seed
    # aggregation at all. Collapsing the seeds is the whole point here.
    by_path = os.path.join(RESULTS, "summary_by_complex.csv")

    # The multi-GPU check has to stay audible. It used to be a warning
    # printed into the markdown header; with the markdown gone it goes to the
    # console, because the design assumes a single architecture and silently
    # mixing two would make the seed medians incomparable.
    if len(gpus) > 1:
        print("  WARNING  more than one GPU model across runs: %s" %
              ", ".join(gpus))
        print("           numerics depend on the architecture -- check "
              "summary.csv before comparing")

    def fmt(vals, nd=3):
        m = median(vals)
        return "" if m is None else ("%%.%df" % nd) % m

    def sort_key(pdb):
        m = median([r["peptide_rmsd_bb"]
                    for r in by[pdb].get("ligand", [])])
        return m if m is not None else -1.0

    cols = ["pdb_id", "seen_unseen", "peptide_len", "arm", "n_seeds",
            "iptm", "peptide_rmsd_bb", "dockq", "contact_jaccard",
            "n_reversed", "n_valid", "boltz", "gpu"]
    with open(by_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        # Sorted worst-ligand-first, as the markdown table was: it puts the
        # complexes the ligand arm got wrong at the top, where they are read.
        for pdb in sorted(by, key=sort_key):
            for arm in ("chain", "ligand"):
                rs = by[pdb].get(arm)
                if not rs:
                    continue
                first = rs[0]
                # Counts, not medians: "2 of 5 seeds reversed" is a different
                # fact from a median of 0, which is what a median would give.
                n_rev = sum(1 for r in rs if r["reversed"] == "1")
                n_ok = sum(1 for r in rs if r["pb_valid"] == "1")
                w.writerow({
                    "pdb_id": pdb,
                    "seen_unseen": first["seen_unseen"],
                    "peptide_len": first["peptide_len"],
                    "arm": arm,
                    "n_seeds": len(rs),
                    "iptm": fmt([r["iptm"] for r in rs]),
                    "peptide_rmsd_bb": fmt([r["peptide_rmsd_bb"] for r in rs], 2),
                    "dockq": fmt([r["dockq"] for r in rs]),
                    "contact_jaccard": fmt([r["contact_jaccard"] for r in rs], 2),
                    "n_reversed": n_rev,
                    "n_valid": n_ok,
                    # Provenance travelled in the markdown header prose; in a
                    # CSV it belongs on the row, so a reader can tell which
                    # build and card produced any median without opening
                    # another file.
                    "boltz": "/".join(sorted({r["boltz"] for r in rs if r["boltz"]})),
                    "gpu": "/".join(sorted({r["gpu"] for r in rs if r["gpu"]})),
                })
    return csv_path, by_path


def plot(rows):
    """Accuracy against confidence, one panel per accuracy measure.

    Two panels rather than one chart with two y-axes: a dual-axis chart is the
    single most common charting mistake, and these are two measures on two
    different scales. Small multiples keep one axis each.

    Encoding
      x      iptm -- the only confidence field meaning the same in both arms
      y      accuracy; left panel log-scaled because backbone RMSD spans two
             orders of magnitude and a linear axis would compress almost
             every complex into the bottom tenth of the plot
      hue    arm (identity -> categorical)
      area   peptide length (magnitude -> size)

    Every seed is plotted as its own point rather than a per-arm median, so
    the spread between replicates is visible instead of averaged away.
    """
    pts = []
    for r in rows:
        try:
            pts.append((r["arm"], float(r["iptm"]), float(r["peptide_rmsd_bb"]),
                        float(r["dockq"]), int(r["peptide_len"]), r["pdb_id"]))
        except (ValueError, KeyError):
            continue
    if not pts:
        return None

    lengths = [p[4] for p in pts]
    lo, hi = min(lengths), max(lengths)

    def area(n):
        # marker area in pt^2; the floor keeps the smallest dot above the 8px
        # minimum mark size
        return 70 + 430 * ((n - lo) / (hi - lo) if hi > lo else 0)

    # With many complexes the panels get crowded, so fade the marks a little
    # more and label only the extremes.
    alpha = 0.85 if len(pts) <= 60 else 0.55
    worst = sorted(pts, key=lambda p: -p[2])[:2]
    labelled = {p[5] for p in worst if p[0] == "ligand"}

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6), facecolor=SURFACE)
    panels = [
        (axes[0], 2, "peptide backbone RMSD (A)  -  lower is better", True),
        (axes[1], 3, "DockQ  -  higher is better", False),
    ]

    for ax, idx, ylabel, log in panels:
        ax.set_facecolor(SURFACE)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color(GRID)
        ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, labelsize=9)

        for arm in ("chain", "ligand"):
            sub = [p for p in pts if p[0] == arm]
            ax.scatter([p[1] for p in sub], [p[idx] for p in sub],
                       s=[area(p[4]) for p in sub],
                       c=ARM_COLOUR[arm], alpha=alpha,
                       # 2px surface ring so overlapping marks stay separable
                       edgecolors=SURFACE, linewidths=2, zorder=3)

        if log:
            ax.set_yscale("log")
            ax.set_yticks([0.1, 0.3, 1, 3, 10, 30])
            ax.set_yticklabels(["0.1", "0.3", "1", "3", "10", "30"])
        else:
            # CAPRI "incorrect" boundary: a pre-existing, meaningful
            # threshold, not a line drawn to flatter the result.
            ax.axhline(0.23, color=MUTED, linewidth=1, linestyle=(0, (4, 3)),
                       zorder=1)
            ax.text(0.015, 0.30, "DockQ 0.23 - incorrect below", ha="left",
                    va="bottom", fontsize=8, color=MUTED,
                    transform=ax.transAxes)
            ax.set_ylim(-0.05, 1.05)

        ax.set_xlabel("ipTM  (confidence)", fontsize=10, color=TEXT)
        ax.set_ylabel(ylabel, fontsize=10, color=TEXT)

        # Direct labels on the few most informative points only -- never a
        # label on every point.
        seen_here = set()
        for p in pts:
            if p[5] not in labelled or p[0] != "ligand" or p[5] in seen_here:
                continue
            seen_here.add(p[5])
            lo_y, hi_y = ax.get_ylim()
            if log:
                import math as _m
                frac = ((_m.log10(p[idx]) - _m.log10(lo_y))
                        / (_m.log10(hi_y) - _m.log10(lo_y)))
            else:
                frac = (p[idx] - lo_y) / (hi_y - lo_y)
            dy = 20 if frac < 0.25 else -20
            ax.annotate(p[5], (p[1], p[idx]), textcoords="offset points",
                        xytext=(0, dy), ha="center",
                        va="bottom" if dy > 0 else "top",
                        fontsize=8.5, color=TEXT, zorder=4)

    handles = [Line2D([], [], marker="o", linestyle="none", markersize=9,
                      markerfacecolor=ARM_COLOUR[a], markeredgecolor=SURFACE,
                      markeredgewidth=1.5, label=ARM_LABEL[a])
               for a in ("chain", "ligand")]
    handles += [Line2D([], [], linestyle="none", label="")]
    handles += [Line2D([], [], marker="o", linestyle="none",
                       markersize=(area(n) ** 0.5) / 2.6,
                       markerfacecolor=MUTED, markeredgecolor=SURFACE,
                       markeredgewidth=1.5, alpha=0.45,
                       label="%d residues" % n)
                for n in (lo, (lo + hi) // 2, hi)]
    leg = fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
                     fontsize=9.5, handletextpad=0.6, columnspacing=1.8,
                     bbox_to_anchor=(0.5, -0.015))
    for t in leg.get_texts():
        t.set_color(TEXT)

    n_cx = len({p[5] for p in pts})
    fig.suptitle("Does the model know when it is wrong?",
                 fontsize=14, color=TEXT, x=0.5, y=0.97)
    fig.text(0.5, 0.915,
             "%d complexes, every seed plotted. Marker area = peptide length."
             % n_cx, ha="center", fontsize=9.5, color=MUTED)

    fig.tight_layout(rect=(0, 0.07, 1, 0.90))
    os.makedirs(FIGURES, exist_ok=True)
    out = os.path.join(FIGURES, "accuracy_vs_confidence.png")
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return out


def main():
    rows = build()
    csv_path, by_path = write_table(rows)
    fig = plot(rows)
    print("wrote %s   (%d rows, %d columns)" % (
        os.path.relpath(csv_path, ROOT), len(rows), len(FLAT)))
    print("wrote %s" % os.path.relpath(by_path, ROOT))
    if fig:
        print("wrote %s" % os.path.relpath(fig, ROOT))
    missing = sorted({c for r in rows for c in FLAT if r[c] == ""})
    if missing:
        print("  columns with gaps: %s" % ", ".join(missing))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
