#!/usr/bin/env python3
"""Chemistry validity per arm -- secondary endpoint

A protein chain is generated under polymer constraints, so the model 
physically cannot emit a D-amino acid, a 0.6 A carbonyl or a disconnected 
residue.  A SMILES ligand is generated as a free molecule, so it can emit all 
three. This script counts how often each arm does.

Requires the peptide-rep-analysis environment.  Run after 08_remap_ligand.py.
"""

import argparse
import csv
import glob
import os
import re
import sys
import warnings

warnings.filterwarnings("ignore")

import gemmi
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

import posebusters as pb

import _runid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCORING = os.path.join(ROOT, "runs", "scoring")
MANIFEST = os.path.join(ROOT, "data", "curated", "complexes.csv")
OUT = os.path.join(ROOT, "results", "validity.csv")

RECEPTOR = "A"
PEPTIDE = "B"

# THE NAMES BELOW ARE POSEBUSTERS' OWN KEYS, VERIFIED AGAINST ITS OUTPUT.
# An earlier version of this list invented readable names -- "bond_lengths",
# "aromatic_ring_flatness" -- that no module returns. They came back as None,
# were written blank, and were then skipped by the "is not None" guard below,
# so six of the plan's nine checks silently vanished from the endpoint while
# the file still looked full. If you add a check here, run it once and print
# the module's result keys first.
#
# Endpoint 5 of docs/analysis-plan.md: INTERNAL chemistry only.
INTERNAL_CHECKS = [
    "loads",                        # RDKit produced a molecule from the file
    "sanitizes",                    # ... and it survived sanitization
    "passes_valence_checks",
    "passes_kekulization",
    "all_atoms_connected",          # no fragment floating free of the peptide
    "bond_lengths_within_bounds",   # pb: check_geometry
    "bond_angles_within_bounds",    # pb: check_geometry
    "flatness_passes",              # pb: check_flatness -- aromatic rings AND
                                    # double bonds in one key, where the plan
                                    # names two. One key, both checks.
]
# `not_too_many_smallest_rings` is in the plan but this PoseBusters version
# exposes no such check from any module it offers. Omitted rather than faked.

# Measured and reported, but DELIBERATELY NOT part of the endpoint.
#
# The first two are excluded by docs/analysis-plan.md as written: a peptide
# placed in the wrong pocket is a POSE error that DockQ and RMSD already
# measure, so counting it here would score the same mistake twice, once as
# geometry and once as chemistry.
#
# no_internal_clash is excluded by the amendment recorded in the plan's
# "Deviations" section. PoseBusters judges "too close" against ETKDG
# distance-geometry bounds built for a flexible SMALL MOLECULE, where parts
# far apart in the graph should not touch. A folded peptide breaks that
# premise: an alpha helix puts residue i beside residue i+3 by construction,
# and a beta sheet does the same across strands. Measured on this dataset the
# check fails 51% of chain-arm structures that reproduce the crystal to
# within 1 A -- structures that are demonstrably CORRECT -- while its failure
# rate climbs 29% -> 48% -> 70% across the peptide-length terciles. It counts
# atom pairs, not errors. Left in the endpoint it supplied 582 of 602 total
# failures and was the sole source of endpoint 5's significance (p = 0.0002
# with it, p = 0.66 without), pointing against the chain arm purely because
# chain-arm peptides pack tighter.
CONTEXT_CHECKS = [
    "no_clashes",                   # peptide against the receptor
    "not_too_far_away",             # peptide still in contact at all
    "no_internal_clash",            # atoms overlapping within the peptide
]

CHECKS = INTERNAL_CHECKS + CONTEXT_CHECKS


def split_structure(path):
    """Return (peptide_mol, receptor_mol) built from one remapped CIF.

    The two chains are separated before conversion because PoseBusters treats
    the peptide as the molecule under test and the receptor as the "condition"
    it must not clash with.

    The peptide is sanitized (chemistry checks need perceived bonds and
    aromaticity); the receptor is NOT, because it is only used for distance
    comparisons and sanitizing a 342-residue chain is slow and prone to
    failing on something irrelevant to the question.
    """
    st = gemmi.read_structure(path)
    st.setup_entities()

    pep_st = gemmi.Structure()
    pep_st.add_model(gemmi.Model("1"))
    rec_st = gemmi.Structure()
    rec_st.add_model(gemmi.Model("1"))
    for chain in st[0]:
        target = pep_st if chain.name == PEPTIDE else rec_st
        target[0].add_chain(chain.clone())
    pep_st.setup_entities()
    rec_st.setup_entities()

    peptide = Chem.MolFromPDBBlock(
        pep_st.make_pdb_string(), sanitize=True, removeHs=True)
    receptor = Chem.MolFromPDBBlock(
        rec_st.make_pdb_string(), sanitize=False, removeHs=True)
    return peptide, receptor


def unsanitized_peptide(path):
    """Second attempt with sanitization off, to tell two failures apart.
    """
    st = gemmi.read_structure(path)
    st.setup_entities()
    out = gemmi.Structure()
    out.add_model(gemmi.Model("1"))
    for chain in st[0]:
        if chain.name == PEPTIDE:
            out[0].add_chain(chain.clone())
    out.setup_entities()
    return Chem.MolFromPDBBlock(out.make_pdb_string(), sanitize=False,
                                removeHs=True)


def run_checks(peptide, receptor, with_energy=False):
    """Every check we can run on this molecule, as {name: bool}.

    Returns partial results when the molecule is broken: a peptide that does
    not sanitize still yields loads/sanitizes, and that is the whole point --
    the most invalid prediction in the set would otherwise produce no row.
    """
    results = {}

    if peptide is None:
        results["sanitizes"] = False
        return results
    results["sanitizes"] = True

    modules = [
        ("chemistry", lambda: pb.check_chemistry(peptide)),
        ("geometry", lambda: pb.check_geometry(peptide)),
        ("flatness", lambda: pb.check_flatness(peptide)),
        ("connected", lambda: pb.check_all_atoms_connected(peptide)),
    ]
    if receptor is not None:
        modules.append(
            ("distance", lambda: pb.check_intermolecular_distance(peptide, receptor)))
    if with_energy:
        modules.append(("energy", lambda: pb.check_energy_ratio(peptide)))

    for name, fn in modules:
        try:
            results.update(fn().get("results", {}))
        except Exception as exc:                      # noqa: BLE001
            results["module_%s_error" % name] = "%s: %s" % (
                type(exc).__name__, str(exc)[:60])
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--energy", action="store_true",
                    help="also run the force-field energy-ratio check (slow)")
    args = ap.parse_args()

    with open(MANIFEST, encoding="utf-8", newline="") as fh:
        manifest = {r["pdb_id"]: r for r in csv.DictReader(fh)}

    rows = []
    for pdb_id, meta in manifest.items():
        for arm in ("chain", "ligand"):
            for d in sorted(glob.glob(
                    os.path.join(SCORING, "%s-%s-s*" % (pdb_id, arm)))):
              parsed = _runid.parse(os.path.basename(d))
              if parsed is None:
                  continue
              seed = parsed[2]
              for path in sorted(glob.glob(os.path.join(d, "model_*.cif"))):
                m = re.search(r"model_(\d+)\.cif$", path)
                model_id = m.group(1) if m else "0"

                peptide, receptor = split_structure(path)
                loads = True
                if peptide is None:
                    # distinguish "unparseable" from "chemically invalid"
                    loads = unsanitized_peptide(path) is not None

                res = run_checks(peptide, receptor, with_energy=args.energy)
                res["loads"] = loads

                row = {
                    "pdb_id": pdb_id,
                    "arm": arm,
                    "seed": seed,
                    "model": model_id,
                    "seen_unseen": meta.get("seen_unseen", ""),
                    "peptide_len": meta.get("peptide_size", ""),
                    "n_atoms": peptide.GetNumAtoms() if peptide else "",
                }
                for name in CHECKS:
                    v = res.get(name)
                    # blank, not 0, when a check could not run: "not measured"
                    # and "failed" are different and must not be summed
                    # together into a validity count
                    row[name] = "" if v is None else int(bool(v))
                # INTERNAL_CHECKS, not CHECKS: n_failed and pb_valid are
                # endpoint 5, and the three CONTEXT_CHECKS are excluded from
                # it -- two by the plan, one by its amendment. All three stay
                # in the CSV as their own columns.
                failed = [n for n in INTERNAL_CHECKS
                          if res.get(n) is not None and not res[n]]
                row["n_failed"] = len(failed)
                row["failed"] = ";".join(failed)
                row["pb_valid"] = int(not failed)
                row["errors"] = ";".join(
                    "%s=%s" % (k, v) for k, v in res.items()
                    if k.startswith("module_"))
                rows.append(row)

    cols = (["pdb_id", "arm", "seed", "model", "seen_unseen", "peptide_len", "n_atoms",
             "pb_valid", "n_failed"] + CHECKS + ["failed", "errors"])
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print("wrote %s" % os.path.relpath(OUT, ROOT))
    print("  predictions checked  %d" % len(rows))
    print()
    # the endpoint itself: a valid count per arm
    print("  %-8s %6s %6s  %s" % ("arm", "valid", "total", "failures"))
    for arm in ("chain", "ligand"):
        sub = [r for r in rows if r["arm"] == arm]
        bad = [r for r in sub if not r["pb_valid"]]
        print("  %-8s %6d %6d  %s" % (
            arm, sum(r["pb_valid"] for r in sub), len(sub),
            ", ".join("%s(%s)" % (r["pdb_id"], r["failed"]) for r in bad) or "-"))
    errs = [r for r in rows if r["errors"]]
    for r in errs:
        print("  MODULE ERROR  %s-%s: %s" % (r["pdb_id"], r["arm"], r["errors"]))
    # Invalid chemistry is the measurement, never a pipeline failure, so this
    # exits 0 even when every prediction fails.  Only a module crash is a bug.
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
