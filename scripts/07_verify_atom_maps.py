#!/usr/bin/env python3
"""Gate: does atom_maps.json still describe the ligand-arm output?
Run before 08_remap_ligand.py.
"""

import csv        
import glob       
import json       
import math
import os
import re
import statistics
import sys

import _runid


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRED = os.path.join(ROOT, "runs", "predictions")
MAPS = os.path.join(ROOT, "data", "curated", "atom_maps.json")
MANIFEST = os.path.join(ROOT, "data", "curated", "complexes.csv")
OUT = os.path.join(ROOT, "results", "atom_map_check.csv")

# Engh & Huber (1991), Acta Cryst A47:392 
# The Tolerance is the actual design decision
BONDS = {
    "N-CA":    (1.458, 0.15),
    "CA-C":    (1.525, 0.15),
    "C-O":     (1.231, 0.15),
    "C-N(+1)": (1.329, 0.15),
}


def hetatm_rows(path):
    """(element, atom_name, xyz) for each HETATM, in file order.
    """
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("HETATM"):
                p = line.split()
                out.append((p[2], p[3], (float(p[10]), float(p[11]), float(p[12]))))
    return out


def check_one(cif, atoms):
    """Verify one prediction's atom map.  Returns (map_ok, detail).
    """
    rows = hetatm_rows(cif)
    detail = {"n_map": len(atoms), "n_cif": len(rows)}

    if len(rows) != len(atoms):
        detail["error"] = "atom count %d vs map %d" % (len(rows), len(atoms))
        return False, detail

    # Check element order
    bad = [i for i, (a, r) in enumerate(zip(atoms, rows)) if a["element"] != r[0]]
    if bad:
        i = bad[0]
        detail["error"] = "element order diverges at index %d (map %s, cif %s)" % (
            i, atoms[i]["element"], rows[i][0])
        return False, detail

    xyz = [r[2] for r in rows]

    # Check backbone bond lengths
    by_key = {}
    for i, a in enumerate(atoms):
        if a["atom_name"] in ("N", "CA", "C", "O"):
            by_key[(a["res_num"], a["atom_name"])] = i
    residues = sorted({a["res_num"] for a in atoms})

    pairs = {label: [] for label in BONDS}

    # intra-residue bonds
    for r in residues:
        for label, (x, y) in (("N-CA", ("N", "CA")), ("CA-C", ("CA", "C")), ("C-O", ("C", "O"))):
            if (r, x) in by_key and (r, y) in by_key:
                pairs[label].append((by_key[(r, x)], by_key[(r, y)]))

    # inter-residue: the peptide bond, C of residue k to N of residue k+1.
    for k in range(len(residues) - 1):
        a, b = (residues[k], "C"), (residues[k + 1], "N")
        if a in by_key and b in by_key:
            pairs["C-N(+1)"].append((by_key[a], by_key[b]))

    map_ok = True
    for label, (reference, tol) in BONDS.items():
        d = [math.dist(xyz[i], xyz[j]) for i, j in pairs[label]]
        if not d:
            detail[label] = ""
            continue
        med = statistics.median(d)
        
        detail[label] = "%.2f (%.2f-%.2f)" % (med, min(d), max(d))
        if abs(med - reference) > tol:
            map_ok = False

            detail.setdefault(
                "error",
                "%s median %.2f A, expected %.2f -- map permuted" % (
                    label, med, reference))

    return map_ok, detail


def main():
    maps = json.load(open(MAPS, encoding="utf-8"))
    with open(MANIFEST, encoding="utf-8", newline="") as fh:
        ids = [r["pdb_id"] for r in csv.DictReader(fh)]

    results = []
    failures = []

    for pdb_id in ids:
        if pdb_id not in maps:
            failures.append("%s: absent from atom_maps.json" % pdb_id)
            continue
        atoms = maps[pdb_id]["atoms"]

        # One output directory per seed: <pdb>-ligand-s<seed>. Atom ORDER is a
        # property of the SMILES and RDKit's traversal of it, not of sampling,
        # so all five seeds must agree -- checking every one is cheap insurance
        # against a permutation in a single run, which would silently mislabel
        # every residue that run's remap produces.
        #
        # _runid.parse rather than trusting the glob: it is what rejects the
        # helper directories, and it is the same parser 08-11 use, so a
        # directory this gate accepts is one the rest of the chain will see.
        cifs = []
        for d in sorted(glob.glob(os.path.join(PRED, "%s-ligand-s*" % pdb_id))):
            parsed = _runid.parse(os.path.basename(d))
            if parsed is None:
                continue
            for path in sorted(glob.glob(os.path.join(
                    d, "predictions", "ligand", "ligand_model_*.cif"))):
                cifs.append((parsed[2], path))

        if not cifs:
            failures.append("%s: no ligand-arm CIF" % pdb_id)
            continue
        for seed, cif in cifs:
            m = re.search(r"_model_(\d+)\.cif$", cif)
            model = m.group(1) if m else "?"
            map_ok, detail = check_one(cif, atoms)
            row = {"pdb_id": pdb_id, "seed": seed, "model": model,
                   "map_ok": int(map_ok)}
            row.update(detail)
            results.append(row)
            if not map_ok:
                failures.append("%s seed %s model %s: %s"
                                % (pdb_id, seed, model, detail.get("error", "")))

    cols = ["pdb_id", "seed", "model", "map_ok", "n_map", "n_cif",
            "N-CA", "CA-C", "C-O", "C-N(+1)", "error"]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in results:
            w.writerow(r)

    print("wrote %s" % os.path.relpath(OUT, ROOT))
    print("  predictions checked   %d" % len(results))
    print("  atom map valid        %d" % sum(r["map_ok"] for r in results))
    for f in failures:
        print("  MAP FAILURE   %s" % f)
    if failures:
        print("\nthe atom map does not describe the output -- stop here.")
        return 1
    print("\natom map verified by construction.  Chemistry validity is NOT")
    print("checked here -- run 10_posebusters.py for that.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
