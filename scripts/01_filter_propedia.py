#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path

from Bio import Align

CANONICAL = set("ACDEFGHIKLMNPQRSTVWY")

# Initial Selection Criteria
METHOD = "X-RAY DIFFRACTION"
MAX_RESOLUTION = 2.5
MIN_PEP_LEN, MAX_PEP_LEN = 5, 25
MAX_RECEPTOR_LEN = 600
# Boltz-2 training cutoff, required for seen/unseen-tier representation.
# SOURCE: the Boltz-2 paper 
TRAINING_CUTOFF = "2023-06-01"

# A candiate is rejected if its receptor is >= this identity against any previously accepted candidate.
MAX_RECEPTOR_IDENTITY = 0.40

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_IN = ROOT / "data" / "raw" / "propedia" / "propedia26_v15.csv"
DEFAULT_OUT = ROOT / "data" / "curated" / "candidates.csv"


def rel(p: Path) -> str:
    """Path relative to the repo root for display, or absolute if it lies
    outside it -- relative_to() raises rather than returning an absolute path,
    which would otherwise crash the final print for any --out elsewhere."""
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def as_float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def pct_identity(a: str, b: str, aligner: Align.PairwiseAligner) -> float:
    """Sequence identity = identical aligned positions / length of the SHORTER
    sequence, from a global (Needleman-Wunsch, BLOSUM62) alignment. 
    The shorter-sequence denominator is the conservative choice
    """
    if a == b:
        return 1.0
    shorter = min(len(a), len(b))
    if shorter == 0:
        return 0.0
    aln = next(iter(aligner.align(a, b)))
    ta, tb = aln[0], aln[1]
    identical = sum(1 for x, y in zip(ta, tb) if x == y and x != "-")
    return identical / shorter


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--propedia", type=Path, default=DEFAULT_IN)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--want", type=int, default=30, help="candidates to emit")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if not args.propedia.exists():
        sys.exit(
            f"missing {args.propedia}\n"
            "Download (64 MB):\n"
            "  curl -L -o data/raw/propedia/propedia26_v15.csv \\\n"
            "    https://zenodo.org/api/records/21558188/files/propedia26_v15.csv/content"
        )

    with open(args.propedia, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter=";"))

    funnel: list[tuple[str, int]] = [("all Propedia PEP-PRO rows", len(rows))]

    def keep(label, filter, seq):
        out = [r for r in seq if filter(r)]
        funnel.append((label, len(out)))
        return out

    # -------------------------------------------------------------------------------
    # Metadata Filtering
    #
    # This is the first stage of selection, and the only one that is not
    # greedy. It is a series of independent, stateless filters that remove
    # rows that are clearly unsuitable for the benchmark. The remaining rows
    # are then stratified and greedily selected under a receptor-identity ceiling.
    # -------------------------------------------------------------------------------
    cur = rows
    cur = keep(f"method == {METHOD}",
                lambda r: r["STRUCTURE_METHOD"] == METHOD,
                cur)
    cur = keep(f"resolution <= {MAX_RESOLUTION} A",
                lambda r: (v := as_float(r["RESOLUTION"])) is not None and v <= MAX_RESOLUTION,
                cur)
    cur = keep(f"peptide {MIN_PEP_LEN}-{MAX_PEP_LEN} residues",
                lambda r: (v := as_float(r["PEPTIDE_SIZE"])) is not None and MIN_PEP_LEN <= v <= MAX_PEP_LEN,
                cur)
    cur = keep(f"receptor <= {MAX_RECEPTOR_LEN} residues",
               lambda r: (v := as_float(r["PROTEIN_SIZE"])) is not None and v <= MAX_RECEPTOR_LEN,
                cur)
    cur = keep("peptide canonical residues only",
               lambda r: bool(r["PEPTIDE_SEQ"].strip()) and set(r["PEPTIDE_SEQ"].upper()) <= CANONICAL,
               cur)
    cur = keep("receptor canonical residues only",
               lambda r: bool(r["PROTEIN_SEQ"].strip()) and set(r["PROTEIN_SEQ"].upper()) <= CANONICAL,
               cur)
    
    # Invariant check and assertion: peptide chain and receptor chain must be different
    same = [r["id"] for r in cur
            if r["PEPTIDE_CHAIN"].strip() == r["PROTEIN_CHAIN"].strip()]
    if same:
        sys.exit(f"invariant violated: peptide chain == receptor chain in "
                 f"{len(same)} rows, e.g. {same[:5]}")

    # Collapse to one row per PDB entry, keeping the first row seen for each PDB ID.
    by_pdb: dict[str, dict] = {}
    for r in cur:
        by_pdb.setdefault(r["PDB_ID"].upper(), r)
    cur = list(by_pdb.values())
    funnel.append(("one row per PDB entry", len(cur)))

    # Print the funnel
    width = max(len(s) for s, _ in funnel)
    prev = None
    print("\nFILTER FUNNEL")
    for label, n in funnel:
        delta = "" if prev is None else f"  (-{prev - n})"
        print(f"  {label:<{width}}  {n:>6}{delta}")
        prev = n

    if not cur:
        sys.exit("\nno candidates survived -- relax a threshold")

    for r in cur:
        r["_len"] = int(float(r["PEPTIDE_SIZE"]))
        r["_unseen"] = r["DEPOSITION_DATE"] > TRAINING_CUTOFF

    def bucket(n):
        return "short(5-9)" if n <= 9 else "medium(10-16)" if n <= 16 else "long(17-25)"

    groups: dict[tuple, list] = defaultdict(list)
    for r in cur:
        groups[(bucket(r["_len"]), r["_unseen"])].append(r)
    for g in groups.values():
        g.sort(key=lambda r: (as_float(r["RESOLUTION"]), r["PDB_ID"]))

    # =====================================================================
    # STEP 6 -- greedy selection under a receptor-identity ceiling (D1)
    # ---------------------------------------------------------------------
    # We do not cluster all ~5,300 receptors (~14M alignments). We only need
    # the SELECTED set to be mutually non-redundant, so we walk candidates in
    # quality order and accept one only if it is below the identity ceiling
    # against everything already accepted: ~N_selected x N_examined
    # alignments. This is what CD-HIT / MMseqs2 linclust do conceptually --
    # greedy incremental clustering with a representative -- without
    # materialising clusters we never use. Because every accepted candidate is
    # pairwise non-redundant, ANY subset of the output is too, which is what
    # lets 02 reject some and keep the rest valid.
    #
    # Candidates are tried in strata-interleaved order (best of each bucket
    # first, then second-best of each, ...), so the quota fills evenly instead
    # of exhausting one bucket first.
    # =====================================================================
    aligner = Align.PairwiseAligner(scoring="blastp")
    aligner.mode = "global"

    ordered = [cand
               for tier in zip_longest(*(groups[k] for k in sorted(groups)))
               for cand in tier if cand is not None]

    picked: list[dict] = []
    n_redundant = 0
    for cand in ordered:
        if len(picked) >= args.want:
            break

        # Compare the identity of the candidate's receptor against all previously accepted candidates.
        worst = max((pct_identity(cand["PROTEIN_SEQ"], acc["PROTEIN_SEQ"], aligner)
                     for acc in picked), default=0.0)
        if worst >= MAX_RECEPTOR_IDENTITY:
            n_redundant += 1
            continue

        cand["_max_identity"] = f"{worst:.3f}"
        picked.append(cand)

    n_examined = len(picked) + n_redundant

    # Report what is selected
    print(f"\nRECEPTOR NON-REDUNDANCY (global alignment, identity over the "
          f"shorter sequence)")
    print(f"  ceiling               < {MAX_RECEPTOR_IDENTITY:.0%}")
    print(f"  candidates examined     {n_examined}")
    print(f"  rejected as redundant   {n_redundant}")
    if picked:
        mx = max(float(r["_max_identity"]) for r in picked)
        print(f"  max pairwise identity   {mx:.1%}  (all pairs below ceiling)")

    print(f"\nSELECTED {len(picked)} candidates")
    print(f"  by length : {dict(Counter(bucket(r['_len']) for r in picked))}")
    print(f"  seen/unseen (cutoff {TRAINING_CUTOFF}): "
          f"{dict(Counter('unseen' if r['_unseen'] else 'seen' for r in picked))}")

    # Write the selected candidates to a CSV file
    cols = ["id", "PDB_ID", "PEPTIDE_CHAIN", "PROTEIN_CHAIN", "PEPTIDE_SEQ",
            "PEPTIDE_SIZE", "PROTEIN_SEQ", "PROTEIN_SIZE", "RESOLUTION",
            "STRUCTURE_METHOD", "DEPOSITION_DATE", "organism", "TITLE",
            "seq100_clusters", "leader_id"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([c.lower() for c in cols] + ["seen_unseen", "max_receptor_identity"])
        for r in picked:
            w.writerow([r.get(c, "") for c in cols]
                       + ["unseen" if r["_unseen"] else "seen",
                          r.get("_max_identity", "")])

    print(f"\nwrote {rel(args.out)}")
    print("next: python scripts/02_validate_structures.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
