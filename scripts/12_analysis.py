#!/usr/bin/env python3
"""The pre-specified analysis from docs/analysis-plan.md. Nothing descriptive.

Inputs   results/confidence.csv   (06)
         results/geometry.csv     (09)
         results/validity.csv     (10, optional -- secondary endpoint 5)
Outputs  results/stats_endpoints.csv              primary + secondary tests
         results/stats_subgroups.csv              subgroup effect sizes (gated)
         results/stats_descriptive.csv            reported, never tested
         results/paired.csv                       one row per complex per endpoint
         results/figures/primary_differences.png
         results/figures/forest.png
         results/figures/calibration.png
         results/figures/success_rates.png
         results/figures/slope.png
         results/figures/subgroups_dumbbell.png

WHY THIS IS SEPARATE FROM 11_summarise.py
  11 is the record: one row per prediction, nothing combined, every number
  traceable to a run and a GPU. It must not change because an analysis choice
  changed. 12 is the argument: it collapses 1230 runs to 123 paired
  differences and applies decisions -- best-of-5, which endpoint is primary,
  which test, which correction. Keeping them apart means the record cannot
  drift to suit the analysis, and this file stays short enough to audit.

EVERY CHOICE HERE COMES FROM THE PLAN, NOT FROM THE DATA
  Endpoints, the seed rule, the tests, the correction and the subgroup gate are
  transcribed from docs/analysis-plan.md. If you want to change one, change the
  plan first and say why -- that is the whole point of having written it down
  before the numbers existed.
"""

import csv
import os
import sys
from math import comb, isnan

import numpy as np
from scipy.stats import wilcoxon, spearmanr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(RESULTS, "figures")

# Palette: the same two categorical slots 11 uses, so a reader moving between
# the record's figures and this one never has to re-learn which arm is which.
ARM_COLOUR = {"chain": "#257de0", "ligand": "#f47230"}
ARM_LABEL = {"chain": "peptide as protein chain",
             "ligand": "peptide as ligand SMILES"}
TEXT, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"

ALPHA = 0.05            # plan section 6, two-sided
N_BOOT = 10000          # plan section 6, percentile method
BOOT_SEED = 20261217    # fixed: an unseeded bootstrap is not reproducible

# DockQ quality bands, CAPRI convention. Reported as success rates because a
# median hides threshold crossings: an arm can have a better median DockQ and
# still put fewer complexes above "acceptable".
DOCKQ_BANDS = [("acceptable", 0.23), ("medium", 0.49), ("high", 0.80)]


# --------------------------------------------------------------- endpoints
# The plan as a table rather than as prose, so the code cannot quietly test
# something the plan does not name.
#
# `lower_better` is load-bearing. A raw chain-minus-ligand difference means
# "chain is further from the crystal" for RMSD and "chain is closer to the
# crystal" for DockQ -- opposite verdicts from the same sign. Every direction
# count and every CI below is expressed as FAVOURS CHAIN, resolved here once.
ENDPOINTS = [
    # key,              column,              source,        lower_better, label
    ("rmsd_bb",         "peptide_rmsd_bb",   "geometry",    True,
     "peptide backbone RMSD (A)"),
    ("dockq",           "dockq",             "geometry",    False, "DockQ"),
    ("fnat",            "fnat",              "geometry",    False,
     "fraction of native contacts"),
    ("rmsd_all",        "peptide_rmsd_all",  "geometry",    True,
     "all-atom peptide RMSD (A)"),
    ("iptm",            "iptm",              "confidence",  False, "iptm"),
    ("chem_failures",   "n_failed",          "validity",    True,
     "internal chemistry failures"),
    ("contact_jaccard", "contact_jaccard",   "geometry",    False,
     "receptor-contact overlap (Jaccard)"),
]
PRIMARY = "rmsd_bb"
SECONDARY = [e[0] for e in ENDPOINTS if e[0] != PRIMARY]   # the Holm family

# Reported descriptively, never tested (plan section 3).
# `binary` marks a 0/1 flag, which must be summarised as a RATE. A median of a
# binary variable is 0 at any rate below 50%, so it reports "no reversals" for
# a 40% reversal rate -- the exact mistake 11_summarise.py avoids by counting.
DIAGNOSTICS = [
    ("reversed",          "reversed",          "geometry", "N->C reversal", True),
    ("contact_precision", "contact_precision", "geometry", "contact precision", False),
    ("contact_recall",    "contact_recall",    "geometry", "contact recall", False),
    ("receptor_ca_rmsd",  "receptor_ca_rmsd",  "geometry",
     "receptor CA RMSD (A) [control]", False),
]


# ------------------------------------------------------------------ helpers
def fnum(v):
    """CSV cell -> float, or None. Blank and nan are both 'not measured'."""
    if v is None or v == "":
        return None
    try:
        f = float(v)
    except ValueError:
        return None
    return None if isnan(f) else f


def load(name):
    p = os.path.join(RESULTS, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def sign_test(favour, total):
    """Exact two-sided binomial, p=0.5. The plan's most robust statement:
    it depends on the direction of each pair and on no metric scale at all."""
    if total == 0:
        return float("nan")
    k = max(favour, total - favour)
    return min(1.0, 2.0 * sum(comb(total, i) for i in range(k, total + 1)) / 2 ** total)


def boot_median_ci(diffs, rng):
    """Percentile bootstrap CI for the median paired difference."""
    if len(diffs) < 2:
        return float("nan"), float("nan")
    a = np.asarray(diffs, dtype=float)
    idx = rng.integers(0, len(a), size=(N_BOOT, len(a)))
    meds = np.median(a[idx], axis=1)
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def holm(pvalues):
    """Holm-Bonferroni. Returns adjusted p in the input order.

    Step-down, with the running maximum that keeps the sequence monotonic --
    without it an adjusted p can come out below one that was smaller raw.
    """
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adj = [0.0] * len(pvalues)
    running = 0.0
    for rank, i in enumerate(order):
        val = (len(pvalues) - rank) * pvalues[i]
        running = max(running, min(1.0, val))
        adj[i] = running
    return adj


# ------------------------------------------------------------------ loading
def build():
    """-> {(pdb, arm): chosen row}, plus the per-complex metadata."""
    conf = load("confidence.csv")
    geom = load("geometry.csv")
    valid = load("validity.csv")

    if conf is None or geom is None:
        sys.exit("results/confidence.csv and results/geometry.csv are required "
                 "-- run 06 and 09 first.")

    missing_sources = set()
    if valid is None:
        missing_sources.add("validity")

    def key(r):
        return (r["pdb_id"], r["arm"], r["seed"], r.get("model", "0"))

    merged = {}
    for src, rows in (("confidence", conf), ("geometry", geom),
                      ("validity", valid or [])):
        for r in rows:
            merged.setdefault(key(r), {}).update(
                {k: v for k, v in r.items() if v != "" or k not in merged[key(r)]})

    # BEST OF 5 BY confidence_score (plan section 4). Selected independently
    # within each arm, which is the point: a user who generates five and keeps
    # the most confident does so inside one representation, never across two.
    best, meta = {}, {}
    for (pdb, arm, _seed, _model), row in merged.items():
        c = fnum(row.get("confidence_score"))
        if c is None:
            continue
        cur = best.get((pdb, arm))
        if cur is None or c > cur[0]:
            best[(pdb, arm)] = (c, row)
        meta.setdefault(pdb, {"seen_unseen": row.get("seen_unseen", ""),
                              "peptide_len": row.get("peptide_len", "")})

    chosen = {k: v[1] for k, v in best.items()}

    # Seed spread, for the reproducibility statement. Measured on iptm because
    # it exists for every run including the four without DockQ.
    spread = {}
    for (pdb, arm, _s, _m), row in merged.items():
        v = fnum(row.get("iptm"))
        if v is not None:
            spread.setdefault((pdb, arm), []).append(v)

    return chosen, meta, spread, missing_sources


def paired(chosen, keyname, column, lower_better):
    """[(pdb, chain_value, ligand_value, favours_chain)] over complete pairs."""
    out = []
    pdbs = {p for (p, _a) in chosen}
    for pdb in sorted(pdbs):
        c = chosen.get((pdb, "chain"))
        l = chosen.get((pdb, "ligand"))
        if c is None or l is None:
            continue
        cv, lv = fnum(c.get(column)), fnum(l.get(column))
        if cv is None or lv is None:
            continue
        favours = (cv < lv) if lower_better else (cv > lv)
        out.append((pdb, cv, lv, favours))
    return out


def test_endpoint(rows, lower_better, rng):
    """Wilcoxon + median difference + bootstrap CI + exact sign test.

    The reported difference is oriented so POSITIVE ALWAYS FAVOURS CHAIN,
    regardless of whether the metric is better high or low.
    """
    if not rows:
        return None
    diffs = [(l - c) if lower_better else (c - l) for _p, c, l, _f in rows]
    favour = sum(1 for r in rows if r[3])
    ties = sum(1 for _p, c, l, _f in rows if c == l)
    lo, hi = boot_median_ci(diffs, rng)
    try:
        # Wilcoxon signed-rank, not a t-test: RMSD is bounded below, strongly
        # right-skewed, and has outliers by nature.
        stat, p = wilcoxon(diffs, alternative="two-sided")
    except ValueError:
        stat, p = float("nan"), float("nan")
    return {
        "n": len(rows), "favour_chain": favour, "ties": ties,
        "median_diff": float(np.median(diffs)), "ci_lo": lo, "ci_hi": hi,
        "p_wilcoxon": float(p), "p_sign": sign_test(favour, len(rows) - ties),
        "diffs": diffs,
    }


# -------------------------------------------------------------- calibration
def calibration(chosen):
    """Does `iptm` predict measured accuracy equally well in the two arms?

    THE QUESTION THIS EXISTS TO ANSWER
      A confidence gap between the arms has two readings: the ligand route
      builds worse poses, or it builds comparable poses and reports lower
      confidence about them. Comparing confidence to confidence cannot tell
      them apart. Correlating each arm's confidence against its own MEASURED
      accuracy can: if both arms rank their own predictions equally well, the
      gap is calibration; if the ligand arm's confidence is also less
      informative, it is failing at both.

    Spearman, not Pearson: the relationship need only be monotonic, and DockQ
    is bounded in [0, 1] with a floor-heavy distribution.
    """
    out = {}
    for arm in ("chain", "ligand"):
        xs, ys = [], []
        for (pdb, a), row in chosen.items():
            if a != arm:
                continue
            x, y = fnum(row.get("iptm")), fnum(row.get("dockq"))
            if x is not None and y is not None:
                xs.append(x); ys.append(y)
        if len(xs) > 2:
            rho, p = spearmanr(xs, ys)
            out[arm] = {"n": len(xs), "rho": float(rho), "p": float(p),
                        "x": xs, "y": ys}
    return out


def success_rates(chosen):
    """Fraction of complexes at or above each DockQ band, per arm."""
    out = {}
    for arm in ("chain", "ligand"):
        vals = [fnum(r.get("dockq")) for (p, a), r in chosen.items() if a == arm]
        vals = [v for v in vals if v is not None]
        out[arm] = {"n": len(vals),
                    **{name: sum(1 for v in vals if v >= thr) for name, thr in DOCKQ_BANDS}}
    return out


def subgroup_members(chosen, meta):
    """[(label, {pdb_id})] for the plan's two pre-specified subgroups.

    Terciles are cut on the complexes actually paired, not on the curation
    manifest: a complex that lost one arm is not in any analysis, so letting it
    move a boundary would shift groups the figures never show.

    Shared by the subgroup table and the dumbbell figure so the two cannot
    report different boundaries for the same word "short".
    """
    pdbs = sorted({p for (p, _a) in chosen}
                  if not chosen else
                  {p for (p, a) in chosen if (p, "chain") in chosen
                   and (p, "ligand") in chosen})

    def plen(p):
        v = str(meta.get(p, {}).get("peptide_len", ""))
        return int(v) if v.isdigit() else -1

    lens = sorted(plen(p) for p in pdbs if plen(p) >= 0)
    t1 = lens[len(lens) // 3] if lens else 0
    t2 = lens[2 * len(lens) // 3] if lens else 0

    def sel(pred):
        return {p for p in pdbs if pred(p)}

    return [
        ("all complexes", set(pdbs)),
        ("short (<= %d aa)" % t1, sel(lambda p: 0 <= plen(p) <= t1)),
        ("medium (%d-%d aa)" % (t1 + 1, t2), sel(lambda p: t1 < plen(p) <= t2)),
        ("long (> %d aa)" % t2, sel(lambda p: plen(p) > t2)),
        ("seen by Boltz-2", sel(lambda p: meta.get(p, {}).get("seen_unseen") == "seen")),
        ("unseen (post-cutoff)", sel(lambda p: meta.get(p, {}).get("seen_unseen") == "unseen")),
    ]


def fig_dumbbell(chosen, meta, rng, path):
    """Each subgroup gets one span; each span gets one dot per arm.

    WHY THIS AND NOT ANOTHER DIFFERENCE PLOT
      forest.png and primary_differences.png both show chain MINUS ligand, so
      a group where both arms degrade together looks identical to one where
      only the ligand arm moves. This plots the two arms' ABSOLUTE medians, so
      the question "does the chain arm also get worse with length, or only the
      ligand arm?" is answerable by eye -- and that distinguishes a general
      difficulty effect from one specific to the representation.

    Whiskers are bootstrap 95% CIs on each arm's median, from the same
    resampler the endpoint tests use.
    """
    groups = subgroup_members(chosen, meta)
    panels = [("peptide_rmsd_bb", "peptide backbone RMSD (A)  -  lower is better", True),
              ("dockq", "DockQ  -  higher is better", False)]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), layout="constrained")
    for ax, (column, xlabel, _lb) in zip(axes, panels):
        _style(ax)
        for i, (label, members) in enumerate(reversed(groups)):
            y = i
            pts = {}
            for arm in ("chain", "ligand"):
                vals = [fnum(chosen[(p, arm)].get(column))
                        for p in members if (p, arm) in chosen]
                vals = [v for v in vals if v is not None]
                if not vals:
                    continue
                med = float(np.median(vals))
                lo, hi = boot_median_ci(vals, rng)
                pts[arm] = (med, lo, hi, len(vals))
            if len(pts) == 2:
                # the connector IS the effect: its length is the gap
                ax.plot([pts["chain"][0], pts["ligand"][0]], [y, y],
                        color=MUTED, linewidth=1.4, zorder=3, alpha=0.7)
            for arm, (med, lo, hi, n) in pts.items():
                ax.plot([lo, hi], [y, y], color=ARM_COLOUR[arm],
                        linewidth=2.6, alpha=0.35, zorder=4,
                        solid_capstyle="round")
                ax.scatter([med], [y], s=80, color=ARM_COLOUR[arm],
                           zorder=5, linewidths=1.5, edgecolors=SURFACE)
            if pts:
                ax.text(1.0, y + 0.3, "n=%d" % max(v[3] for v in pts.values()),
                        transform=ax.get_yaxis_transform(), ha="right",
                        fontsize=8, color=MUTED)
        # separate the two pre-specified subgroup families from "all"
        for boundary in (1.5, 4.5):
            ax.axhline(boundary, color=GRID, linewidth=1, zorder=1)
        ax.set_yticks(range(len(groups)))
        ax.set_yticklabels([g[0] for g in reversed(groups)], fontsize=9, color=TEXT)
        ax.set_ylim(-0.7, len(groups) - 0.3)
        ax.set_xlabel(xlabel, color=MUTED, fontsize=10)

    axes[0].legend(
        handles=[Line2D([], [], marker="o", linestyle="", markersize=9,
                        color=ARM_COLOUR[a], label=ARM_LABEL[a])
                 for a in ("chain", "ligand")],
        frameon=False, fontsize=9, labelcolor=TEXT, loc="lower right")
    fig.suptitle("Both arms by subgroup, median with bootstrap 95% CI",
                 color=TEXT, fontsize=13, x=0.012, ha="left")
    fig.savefig(path, dpi=200, facecolor=SURFACE); plt.close(fig)


def subgroups(chosen, meta, column, lower_better, rng):
    """Pre-specified subgroups: seen/unseen, and peptide-length tercile.

    Effect sizes and CIs only -- the plan forbids standalone subgroup p-values,
    and this function is called only when the overall endpoint is significant.
    """
    rows = paired(chosen, None, column, lower_better)
    out = []
    for label, members in subgroup_members(chosen, meta):
        if label == "all complexes":
            continue
        sel = [r for r in rows if r[0] in members]
        if len(sel) < 3:
            continue
        diffs = [(l - c) if lower_better else (c - l) for _p, c, l, _f in sel]
        lo, hi = boot_median_ci(diffs, rng)
        out.append({"label": label, "n": len(sel),
                    "favour_chain": sum(1 for r in sel if r[3]),
                    "median_diff": float(np.median(diffs)),
                    "ci_lo": lo, "ci_hi": hi})
    return out


# ----------------------------------------------------------------- figures
def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=9)


def fig_primary(res, label, path):
    """Every complex's paired difference, sorted. The primary endpoint's picture."""
    d = sorted(res["diffs"])
    fig, ax = plt.subplots(figsize=(9, 4.5))
    _style(ax)
    colours = [ARM_COLOUR["chain"] if v > 0 else ARM_COLOUR["ligand"] for v in d]
    ax.scatter(range(len(d)), d, s=22, c=colours, zorder=3, linewidths=0)
    ax.axhline(0, color=TEXT, linewidth=1.2, zorder=2)
    ax.set_xlabel("complex, ordered by difference", color=MUTED, fontsize=10)
    ax.set_ylabel("%s\n(positive favours chain)" % label, color=TEXT, fontsize=10)
    ax.set_title("Paired difference per complex, best of 5 seeds",
                 color=TEXT, fontsize=12, loc="left")
    ax.legend(handles=[Line2D([], [], marker="o", linestyle="", color=ARM_COLOUR[a],
                              label=ARM_LABEL[a] + " better") for a in ("chain", "ligand")],
              frameon=False, fontsize=9, labelcolor=TEXT, loc="upper left")
    fig.tight_layout(); fig.savefig(path, dpi=200, facecolor=SURFACE); plt.close(fig)


def fig_forest(results, path):
    """One row per endpoint: the PROPORTION of complexes favouring chain.

    Proportion rather than the raw median difference, because the endpoints
    carry different units -- angstroms, Jaccard, a failure count -- and a
    single shared axis is the only honest way to show them together. The plan
    also calls the direction count the most robust statement available, since
    it depends on no metric scale. Median differences with units are in the
    markdown table, where each row can state its own.
    """
    keys = [k for k, _c, _s, _lb, _lab in ENDPOINTS if results.get(k)]
    labels = {k: lab for k, _c, _s, _lb, lab in ENDPOINTS}
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(keys) + 2))
    _style(ax)
    ax.axvline(0.5, color=TEXT, linewidth=1.2, zorder=2)
    for i, k in enumerate(reversed(keys)):
        r = results[k]
        prop = r["favour_chain"] / r["n"] if r["n"] else float("nan")
        colour = ARM_COLOUR["chain"] if prop >= 0.5 else ARM_COLOUR["ligand"]
        ax.scatter([prop], [i], s=70, color=colour, zorder=4, linewidths=0)
        ax.text(1.02, i, "%d/%d" % (r["favour_chain"], r["n"]),
                va="center", fontsize=9, color=MUTED)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([labels[k] for k in reversed(keys)], fontsize=9, color=TEXT)
    ax.set_xlim(0, 1.12); ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("proportion of complexes favouring the chain arm",
                  color=MUTED, fontsize=10)
    ax.set_title("Direction of effect, every endpoint", color=TEXT, fontsize=12, loc="left")
    fig.tight_layout(); fig.savefig(path, dpi=200, facecolor=SURFACE); plt.close(fig)


def fig_calibration(cal, path):
    """Binned accuracy against confidence, one line per arm.

    If the two curves sit at different HEIGHTS, the arms differ in accuracy.
    If they differ in SLOPE, confidence does not mean the same thing in the two
    arms -- which is the finding that would make cross-representation ranking
    by iptm unsound.
    """
    fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
    _style(ax)
    for arm, d in cal.items():
        x, y = np.asarray(d["x"]), np.asarray(d["y"])
        qs = np.quantile(x, np.linspace(0, 1, 6))
        qs[-1] += 1e-9
        bx, by = [], []
        for lo, hi in zip(qs[:-1], qs[1:]):
            m = (x >= lo) & (x < hi)
            if m.sum():
                bx.append(float(np.median(x[m]))); by.append(float(np.median(y[m])))
        ax.scatter(x, y, s=14, color=ARM_COLOUR[arm], alpha=0.35, linewidths=0, zorder=3)
        ax.plot(bx, by, color=ARM_COLOUR[arm], linewidth=2, zorder=4,
                label="%s  (rho %.2f)" % (ARM_LABEL[arm], d["rho"]))
    ax.axhline(0.23, color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=2)
    # transAxes, not data coordinates: iptm spans roughly 0.62-1.0 here, so a
    # literal x of 0.015 put this label a long way off the left of the canvas
    # -- it vanished from the figure, and the stray artist was what made
    # constrained_layout give up and warn.
    ax.text(0.012, 0.255, "DockQ 0.23 - incorrect below", fontsize=8,
            color=MUTED, transform=ax.transAxes)
    ax.set_xlabel("iptm (confidence)", color=MUTED, fontsize=10)
    ax.set_ylabel("DockQ (measured accuracy)", color=TEXT, fontsize=10)
    ax.set_title("Does confidence predict accuracy equally in both arms?",
                 color=TEXT, fontsize=12, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="lower right")
    fig.savefig(path, dpi=200, facecolor=SURFACE); plt.close(fig)


def fig_success(sr, path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    _style(ax)
    width, xs = 0.36, np.arange(len(DOCKQ_BANDS))
    for i, arm in enumerate(("chain", "ligand")):
        n = sr[arm]["n"] or 1
        vals = [100.0 * sr[arm][name] / n for name, _t in DOCKQ_BANDS]
        bars = ax.bar(xs + (i - 0.5) * width, vals, width * 0.92,
                      color=ARM_COLOUR[arm], label=ARM_LABEL[arm], zorder=3,
                      linewidth=0)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, "%.0f%%" % v,
                    ha="center", fontsize=9, color=TEXT)
    ax.set_xticks(xs)
    ax.set_xticklabels(["%s\n(>= %.2f)" % (n, t) for n, t in DOCKQ_BANDS], fontsize=9)
    ax.set_ylabel("complexes reaching the band (%)", color=TEXT, fontsize=10)
    ax.set_ylim(0, 105)
    ax.set_title("Success rate by DockQ band, best of 5 seeds",
                 color=TEXT, fontsize=12, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT)
    fig.tight_layout(); fig.savefig(path, dpi=200, facecolor=SURFACE); plt.close(fig)


def fig_slope(rows, label, path):
    """One line per complex, chain value to ligand value.

    Shows whether the effect is uniform or carried by a subset -- a question a
    median and a CI cannot answer.
    """
    fig, ax = plt.subplots(figsize=(6, 6))
    _style(ax)
    for _p, c, l, favours in rows:
        ax.plot([0, 1], [c, l], linewidth=1,
                color=ARM_COLOUR["chain"] if favours else ARM_COLOUR["ligand"],
                alpha=0.55, zorder=3)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["chain", "ligand"], fontsize=10, color=TEXT)
    ax.set_xlim(-0.15, 1.15)
    ax.set_ylabel(label, color=TEXT, fontsize=10)
    ax.set_title("Per-complex change between arms", color=TEXT, fontsize=12, loc="left")
    ax.legend(handles=[Line2D([], [], color=ARM_COLOUR[a], label=ARM_LABEL[a] + " better")
                       for a in ("chain", "ligand")],
              frameon=False, fontsize=9, labelcolor=TEXT)
    fig.tight_layout(); fig.savefig(path, dpi=200, facecolor=SURFACE); plt.close(fig)


# -------------------------------------------------------------------- main
def main():
    os.makedirs(FIGURES, exist_ok=True)
    rng = np.random.default_rng(BOOT_SEED)
    chosen, meta, spread, missing = build()

    col = {k: (c, lb, lab) for k, c, _s, lb, lab in ENDPOINTS}
    src = {k: s for k, _c, s, _lb, _lab in ENDPOINTS}

    # Every endpoint, tested identically. Which ones are correctable as a
    # family is decided below, not here.
    rows_by, results = {}, {}
    for k, c, s, lb, _lab in ENDPOINTS:
        if s in missing:
            continue
        rws = paired(chosen, k, c, lb)
        rows_by[k] = rws
        r = test_endpoint(rws, lb, rng)
        if r:
            results[k] = r

    # HOLM across the secondary family only; the primary is not corrected
    # (plan section 6). The family is whatever was actually measurable -- if an
    # endpoint's source is missing the correction is over fewer tests, which is
    # LESS conservative, so it is stated loudly rather than hidden.
    fam = [k for k in SECONDARY if k in results]
    adj = holm([results[k]["p_wilcoxon"] for k in fam])
    for k, a in zip(fam, adj):
        results[k]["p_holm"] = a

    primary_sig = (PRIMARY in results
                   and results[PRIMARY]["p_wilcoxon"] < ALPHA)

    cal = calibration(chosen)
    sr = success_rates(chosen)

    # ---- figures
    if PRIMARY in results:
        fig_primary(results[PRIMARY], col[PRIMARY][2],
                    os.path.join(FIGURES, "primary_differences.png"))
        fig_slope(rows_by[PRIMARY], col[PRIMARY][2],
                  os.path.join(FIGURES, "slope.png"))
    fig_forest(results, os.path.join(FIGURES, "forest.png"))
    fig_dumbbell(chosen, meta, rng, os.path.join(FIGURES, "subgroups_dumbbell.png"))
    if cal:
        fig_calibration(cal, os.path.join(FIGURES, "calibration.png"))
    fig_success(sr, os.path.join(FIGURES, "success_rates.png"))

    # ---- paired.csv: the per-complex numbers behind every test
    pcsv = os.path.join(RESULTS, "paired.csv")
    with open(pcsv, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["endpoint", "pdb_id", "seen_unseen", "peptide_len",
                    "chain", "ligand", "diff_favouring_chain", "favours_chain"])
        for k, rws in rows_by.items():
            lb = col[k][1]
            for pdb, c, l, fav in rws:
                w.writerow([k, pdb, meta.get(pdb, {}).get("seen_unseen", ""),
                            meta.get(pdb, {}).get("peptide_len", ""),
                            "%.4f" % c, "%.4f" % l,
                            "%.4f" % ((l - c) if lb else (c - l)), int(fav)])

    # ---- stats_endpoints.csv: the primary and the secondary family
    #
    # One row per endpoint, in the shape the tests produce. `median_diff` is
    # oriented so POSITIVE ALWAYS FAVOURS CHAIN, whichever direction the raw
    # metric is better in -- the orientation is the analysis's, not the
    # metric's, and reading these columns without that in mind inverts half
    # of them.
    ecsv = os.path.join(RESULTS, "stats_endpoints.csv")
    ecols = ["endpoint", "role", "metric_column", "lower_is_better", "n",
             "median_diff", "ci_lo", "ci_hi", "median_interpretable",
             "favour_chain", "favour_ligand", "ties",
             "p_wilcoxon", "p_sign", "p_holm", "holm_family_size"]
    with open(ecsv, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=ecols)
        w.writeheader()
        for k, column, src, lower_better, label in ENDPOINTS:
            if k not in results:
                # Written as a row, not omitted: an endpoint that could not be
                # computed is a fact about the run, and a silently absent row
                # is indistinguishable from an endpoint nobody specified.
                w.writerow({"endpoint": label, "role":
                            "primary" if k == PRIMARY else "secondary",
                            "metric_column": column,
                            "lower_is_better": int(lower_better),
                            "n": 0, "median_interpretable": "",
                            "holm_family_size": len(fam)})
                continue
            r = results[k]
            n_tie = r["ties"]
            n_chain = r["favour_chain"]
            # A median of a near-constant integer endpoint is 0 and its
            # bootstrap CI collapses onto [0, 0]. The flag says so in the
            # data, so a reader plotting median_diff does not silently plot a
            # zero that means "mostly tied" next to one that means "no
            # effect".
            flat = (r["median_diff"] == 0.0
                    and r["ci_lo"] == 0.0 and r["ci_hi"] == 0.0)
            w.writerow({
                "endpoint": label,
                "role": "primary" if k == PRIMARY else "secondary",
                "metric_column": column,
                "lower_is_better": int(lower_better),
                "n": r["n"],
                "median_diff": "%.6f" % r["median_diff"],
                "ci_lo": "%.6f" % r["ci_lo"],
                "ci_hi": "%.6f" % r["ci_hi"],
                "median_interpretable": int(not flat),
                "favour_chain": n_chain,
                "favour_ligand": r["n"] - n_chain - n_tie,
                "ties": n_tie,
                "p_wilcoxon": "%.6g" % r["p_wilcoxon"],
                "p_sign": "%.6g" % r["p_sign"],
                # Holm applies to the secondary family only; the primary is a
                # single pre-specified test and is left uncorrected.
                "p_holm": "" if k == PRIMARY
                          else "%.6g" % r.get("p_holm", float("nan")),
                "holm_family_size": len(fam),
            })

    # ---- stats_subgroups.csv: effect sizes only, and gated
    scsv = os.path.join(RESULTS, "stats_subgroups.csv")
    with open(scsv, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=[
            "subgroup", "n", "median_diff", "ci_lo", "ci_hi",
            "favour_chain", "gated"])
        w.writeheader()
        # The plan: "no test is run on a subgroup unless the overall endpoint
        # is significant", and subgroups carry effect sizes and CIs, never
        # standalone p-values. Both rules are enforced here rather than
        # trusted to whoever reads the file -- note there is no p column.
        if not primary_sig:
            w.writerow({"subgroup": "NOT RUN -- primary endpoint did not "
                                    "reach alpha %.2f" % ALPHA, "gated": 1})
        else:
            for sg in subgroups(chosen, meta, col[PRIMARY][0],
                                col[PRIMARY][1], rng):
                w.writerow({
                    "subgroup": sg["label"], "n": sg["n"],
                    "median_diff": "%.6f" % sg["median_diff"],
                    "ci_lo": "%.6f" % sg["ci_lo"],
                    "ci_hi": "%.6f" % sg["ci_hi"],
                    "favour_chain": sg["favour_chain"], "gated": 0,
                })

    # ---- stats_descriptive.csv: everything reported but never tested
    #
    # Long format (section, measure, arm, n, value), because these four
    # sections have four different shapes -- a correlation, a count with a
    # percentage, a median per arm, a dispersion -- and forcing them into one
    # wide table would produce a sheet that is mostly empty cells.
    dcsv = os.path.join(RESULTS, "stats_descriptive.csv")
    with open(dcsv, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=[
            "section", "measure", "arm", "n", "value", "note"])
        w.writeheader()

        # The analysis parameters, so the file explains its own provenance
        # without a second document.
        for measure, value, note in [
                ("alpha", ALPHA, "two-sided"),
                ("bootstrap_resamples", N_BOOT, "percentile method"),
                ("bootstrap_seed", BOOT_SEED, "fixed for reproducibility"),
                ("seed_rule", "best of 5 by confidence_score",
                 "chosen independently within each arm"),
                ("primary_endpoint", col[PRIMARY][2], ""),
                ("holm_family_size", len(fam), "secondary endpoints"),
                ("complexes_paired", results.get(PRIMARY, {}).get("n", 0), ""),
        ]:
            w.writerow({"section": "parameters", "measure": measure,
                        "value": value, "note": note})
        for m in sorted(missing):
            w.writerow({"section": "parameters", "measure": "missing_input",
                        "value": "results/%s.csv" % m,
                        "note": "endpoint dropped; Holm family is smaller "
                                "and therefore LESS conservative"})

        # Calibration: iptm against measured DockQ, within each arm. This is
        # what separates a pose-quality difference from a self-assessment
        # difference.
        for arm in ("chain", "ligand"):
            if arm in cal:
                w.writerow({"section": "calibration", "measure": "spearman_rho",
                            "arm": ARM_LABEL[arm], "n": cal[arm]["n"],
                            "value": "%.6f" % cal[arm]["rho"],
                            "note": "iptm vs DockQ, within arm"})
                w.writerow({"section": "calibration", "measure": "spearman_p",
                            "arm": ARM_LABEL[arm], "n": cal[arm]["n"],
                            "value": "%.6g" % cal[arm]["p"], "note": ""})

        for arm in ("chain", "ligand"):
            n = sr[arm]["n"] or 1
            for name, thr in DOCKQ_BANDS:
                w.writerow({"section": "success_rate", "measure": name,
                            "arm": ARM_LABEL[arm], "n": sr[arm]["n"],
                            "value": sr[arm][name],
                            "note": "DockQ >= %.2f; %.1f%% of n"
                                    % (thr, 100.0 * sr[arm][name] / n)})

        # Mechanism diagnostics. N->C reversal is the arm-specific failure: a
        # protein-chain declaration carries sequence direction inherently,
        # whereas a SMILES graph does not, so the ligand route can thread a
        # peptide backwards and the chain route structurally cannot.
        for _k, c, src, lab, is_binary in DIAGNOSTICS:
            if src in missing:
                continue
            rws = paired(chosen, None, c, True)
            if not rws:
                continue
            for arm, idx in (("chain", 1), ("ligand", 2)):
                if is_binary:
                    # A rate, never a median: the median of a 0/1 variable is
                    # 0 at any rate below 50%, which erases the finding.
                    hit = sum(1 for r in rws if r[idx] >= 0.5)
                    w.writerow({"section": "diagnostic", "measure": lab,
                                "arm": ARM_LABEL[arm], "n": len(rws),
                                "value": hit,
                                "note": "count; %.1f%% of n"
                                        % (100.0 * hit / len(rws))})
                else:
                    w.writerow({"section": "diagnostic", "measure": lab,
                                "arm": ARM_LABEL[arm], "n": len(rws),
                                "value": "%.6f"
                                         % float(np.median([r[idx] for r in rws])),
                                "note": "median"})

        # Seed reproducibility: the gap between arms has to clear this noise
        # to mean anything, which is why five seeds were run rather than one.
        sds = {arm: [float(np.std(v, ddof=1)) for (pp, aa), v in spread.items()
                     if aa == arm and len(v) > 1] for arm in ("chain", "ligand")}
        for arm in ("chain", "ligand"):
            if sds[arm]:
                w.writerow({"section": "seed_spread", "measure": "median_sd",
                            "arm": ARM_LABEL[arm], "n": len(sds[arm]),
                            "value": "%.6f" % float(np.median(sds[arm])),
                            "note": "SD of iptm across 5 seeds, per complex"})
                w.writerow({"section": "seed_spread", "measure": "p90_sd",
                            "arm": ARM_LABEL[arm], "n": len(sds[arm]),
                            "value": "%.6f" % float(np.percentile(sds[arm], 90)),
                            "note": ""})
        if sds["chain"] and sds["ligand"]:
            ratio = np.median(sds["ligand"]) / max(np.median(sds["chain"]), 1e-12)
            w.writerow({"section": "seed_spread", "measure": "ligand_over_chain",
                        "n": "", "value": "%.4f" % ratio,
                        "note": "ratio of median seed-to-seed SD"})

    for q in (ecsv, scsv, dcsv):
        print("wrote %s" % os.path.relpath(q, ROOT))
    print("wrote %s" % os.path.relpath(pcsv, ROOT))
    print("  complexes paired      %d" % (results.get(PRIMARY, {}).get("n", 0)))
    print("  endpoints tested      %d of %d" % (len(results), len(ENDPOINTS)))
    print("  Holm family size      %d" % len(fam))
    print("  primary significant   %s" % ("yes" if primary_sig else "no"))
    print("  subgroups             %s" % ("reported" if primary_sig else "GATED (primary not significant)"))
    for m in sorted(missing):
        print("  WARNING  results/%s.csv absent -- endpoint dropped" % m)
    return 0


if __name__ == "__main__":
    sys.exit(main())
