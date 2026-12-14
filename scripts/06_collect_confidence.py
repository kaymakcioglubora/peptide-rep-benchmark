#!/usr/bin/env python3
"""Scrape Boltz confidence JSONs into one tidy table.

Reads  runs/predictions/<PDB>-<arm>/
         predictions/<arm>/confidence_<arm>_model_<k>.json
         run.meta
Joins   data/curated/complexes.csv  (seen_unseen, lengths)
Writes  results/confidence.csv      one row per (pdb_id, arm, seed, model)

Standard library only: no gemmi, rdkit or numpy, so this runs before the
analysis environment exists.

Chain indices: 0 = receptor, 1 = peptide.  04_write_inputs.py always emits the
receptor first, and both arms agree (receptor chains_ptm is the high one in
each).  Nothing downstream should re-derive this.

pair_chains_iptm is ASYMMETRIC -- [0][1] != [1][0].  Both are recorded;
pick one convention in the analysis and hold it for all complexes.
"""

import csv
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRED = os.path.join(ROOT, "runs", "predictions")
MANIFEST = os.path.join(ROOT, "data", "curated", "complexes.csv")
OUT = os.path.join(ROOT, "results", "confidence.csv")

SCALARS = [
    "confidence_score",
    "ptm",
    "iptm",
    "ligand_iptm",
    "protein_iptm",
    "complex_plddt",
    "complex_iplddt",
    "complex_pde",
    "complex_ipde",
]

COLUMNS = (
    ["pdb_id", "arm", "seed", "model"]
    + SCALARS
    + [
        "chains_ptm_receptor",
        "chains_ptm_peptide",
        "pair_iptm_0_1",
        "pair_iptm_1_0",
        "seen_unseen",
        "peptide_len",
        "receptor_len",
        "boltz",
        "torch",
        "gpu",
        "git_commit",
    ]
)


def read_meta(path):
    """run.meta is 'key<whitespace>value' lines; value may contain spaces."""
    meta = {}
    if not os.path.exists(path):
        return meta
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split(None, 1)
            if len(parts) == 2:
                meta[parts[0]] = parts[1].strip()
            elif len(parts) == 1:
                meta[parts[0]] = ""
    return meta


def main():
    if not os.path.isdir(PRED):
        sys.exit("no runs/predictions -- nothing to collect")

    manifest = {}
    with open(MANIFEST, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            manifest[row["pdb_id"]] = row

    rows = []
    problems = []

    for name in sorted(os.listdir(PRED)):
        run_dir = os.path.join(PRED, name)
        if not os.path.isdir(run_dir):
            continue
        if "-" not in name:
            problems.append("%s: directory name is not <PDB>-<arm>" % name)
            continue
        pdb_id, arm = name.rsplit("-", 1)

        meta = read_meta(os.path.join(run_dir, "run.meta"))
        if meta.get("pdb_id") and meta["pdb_id"] != pdb_id:
            problems.append(
                "%s: run.meta says pdb_id=%s" % (name, meta["pdb_id"])
            )
        if meta.get("arm") and meta["arm"] != arm:
            problems.append("%s: run.meta says arm=%s" % (name, meta["arm"]))

        pred_dir = os.path.join(run_dir, "predictions", arm)
        if not os.path.isdir(pred_dir):
            problems.append("%s: no predictions/%s/" % (name, arm))
            continue

        found = sorted(
            f
            for f in os.listdir(pred_dir)
            if f.startswith("confidence_") and f.endswith(".json")
        )
        if not found:
            problems.append("%s: no confidence JSON" % name)
            continue

        for fname in found:
            # confidence_<arm>_model_<k>.json
            stem = fname[: -len(".json")]
            model = stem.rsplit("_", 1)[-1]
            with open(os.path.join(pred_dir, fname), encoding="utf-8") as fh:
                conf = json.load(fh)

            chains = conf.get("chains_ptm", {}) or {}
            pair = conf.get("pair_chains_iptm", {}) or {}

            row = {
                "pdb_id": pdb_id,
                "arm": arm,
                "seed": meta.get("seed", ""),
                "model": model,
                "chains_ptm_receptor": chains.get("0", ""),
                "chains_ptm_peptide": chains.get("1", ""),
                "pair_iptm_0_1": pair.get("0", {}).get("1", ""),
                "pair_iptm_1_0": pair.get("1", {}).get("0", ""),
                "boltz": meta.get("boltz", ""),
                "torch": meta.get("torch", ""),
                "gpu": meta.get("gpu", ""),
                "git_commit": meta.get("git_commit", ""),
            }
            for key in SCALARS:
                if key not in conf:
                    problems.append("%s/%s: missing %s" % (name, fname, key))
                row[key] = conf.get(key, "")

            mrow = manifest.get(pdb_id)
            if mrow is None:
                problems.append("%s: not in complexes.csv" % pdb_id)
                row["seen_unseen"] = ""
                row["peptide_len"] = ""
                row["receptor_len"] = ""
            else:
                row["seen_unseen"] = mrow.get("seen_unseen", "")
                row["peptide_len"] = mrow.get("peptide_size", "")
                row["receptor_len"] = mrow.get("observed_receptor_len", "")

            rows.append(row)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    # pairing report: the analysis needs complete (chain, ligand) pairs
    by_pair = {}
    for row in rows:
        by_pair.setdefault((row["pdb_id"], row["seed"], row["model"]), set()).add(
            row["arm"]
        )
    incomplete = sorted(k for k, v in by_pair.items() if v != {"chain", "ligand"})

    print("wrote %s" % os.path.relpath(OUT, ROOT))
    print("  rows        %d" % len(rows))
    print("  complexes   %d" % len({r["pdb_id"] for r in rows}))
    print("  complete pairs %d / %d" % (len(by_pair) - len(incomplete), len(by_pair)))
    for key in incomplete:
        print("  INCOMPLETE  pdb=%s seed=%s model=%s -> %s"
              % (key[0], key[1], key[2], sorted(by_pair[key])))
    for p in problems:
        print("  PROBLEM     %s" % p)
    if incomplete or problems:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
