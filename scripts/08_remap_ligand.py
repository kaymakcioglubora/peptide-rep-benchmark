#!/usr/bin/env python3
"""Put both arms into one structural format, so one scorer can read them.

WHAT IS AND IS NOT PRESERVED
----------------------------
kept    coordinates (as source strings), element, occupancy, B-factor
        (Boltz writes per-atom pLDDT here), chain ids, model number
restored peptide residue number, residue name, PDB atom name  (ligand arm)
renumb atom serial ids, after sorting both arms into conventional order
        (ascending residue, backbone before side chain)
dropped Boltz metadata blocks that no structural metric reads: _entity_poly,
        _entity_poly_seq, _chem_comp, _pdbx_entity_nonpoly, scheme tables,
        per-residue confidence loops.  The confidence numbers are already in
        results/confidence.csv; the .npz arrays are untouched on disk.
"""

import csv
import glob
import json
import os
import re
import sys


import _runid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRED = os.path.join(ROOT, "runs", "predictions")
DEST = os.path.join(ROOT, "runs", "scoring")
MAPS = os.path.join(ROOT, "data", "curated", "atom_maps.json")
MANIFEST = os.path.join(ROOT, "data", "curated", "complexes.csv")

FIELDS = [
    "group_PDB", "id", "type_symbol", "label_atom_id", "label_alt_id",
    "label_comp_id", "label_seq_id", "auth_seq_id", "pdbx_PDB_ins_code",
    "label_asym_id", "Cartn_x", "Cartn_y", "Cartn_z", "occupancy",
    "label_entity_id", "auth_asym_id", "auth_comp_id", "B_iso_or_equiv",
    "pdbx_PDB_model_num",
]
IDX = {name: i for i, name in enumerate(FIELDS)}
RECEPTOR_ASYM = "A"
PEPTIDE_ASYM = "B"


def read_atom_site(path):
    """Parse _atom_site rows as lists of raw string fields.
    """
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith(("ATOM ", "HETATM ")):
                parts = line.split()
                if len(parts) != len(FIELDS):
                    raise ValueError(
                        "%s: expected %d atom_site fields, got %d: %r"
                        % (path, len(FIELDS), len(parts), line[:90])
                    )
                rows.append(parts)
    return rows


def remap(rows, atoms, source):
    """Return rows with the peptide re-annotated from the atom map.
    """
    het = [r for r in rows if r[IDX["group_PDB"]] == "HETATM"]
    if len(het) != len(atoms):
        raise ValueError(
            "%s: %d HETATM vs %d mapped atoms" % (source, len(het), len(atoms))
        )

    out = []
    k = 0
    for row in rows:
        if row[IDX["group_PDB"]] != "HETATM":
            out.append(list(row))
            continue
        a = atoms[k]
        k += 1
        if row[IDX["type_symbol"]] != a["element"]:
            raise ValueError(
                "%s: element mismatch at mapped atom %d (%s vs %s)"
                % (source, k - 1, row[IDX["type_symbol"]], a["element"])
            )
        new = list(row)
        # Six fields change.  Everything else -- id, element, alt_id,
        # ins_code, chain, coordinates, occupancy, entity, B-factor, model
        # number -- passes through untouched.
        new[IDX["group_PDB"]] = "ATOM"              # polymer, not het group
        new[IDX["label_atom_id"]] = a["atom_name"]  # N98  -> N
        new[IDX["label_comp_id"]] = a["res_name"]   # LIG1 -> ASP
        new[IDX["auth_comp_id"]] = a["res_name"]    # both comp_id fields, or a
                                                    # parser preferring auth_*
                                                    # still sees LIG1
        new[IDX["label_seq_id"]] = str(a["res_num"])  # "." -> real residue
        new[IDX["auth_seq_id"]] = str(a["res_num"])   # 1 (the whole ligand was
                                                      # one "residue") -> real
        out.append(new)
    return out


def residue_sequence(rows, asym):
    """[(res_num, res_name)] for one chain, sorted by residue number.
    """
    seen = []
    known = set()

    for r in rows:
        if r[IDX["label_asym_id"]] != asym:
            continue
        key = int(r[IDX["auth_seq_id"]])
        if key not in known:
            known.add(key)
            seen.append((key, r[IDX["label_comp_id"]]))
    return sorted(seen)


BACKBONE_RANK = {"N": 0, "CA": 1, "C": 2, "O": 3, "OXT": 5}
SIDECHAIN_RANK = 4


def canonicalise(rows):
    """Sort atoms into conventional order and renumber the serial ids.
    """
    asym_order = []
    for r in rows:
        if r[IDX["label_asym_id"]] not in asym_order:
            asym_order.append(r[IDX["label_asym_id"]])

    def key(item):
        i, r = item
        return (
            # 1. keep chains together, receptor first
            asym_order.index(r[IDX["label_asym_id"]]),
            # 2. ascending residue number -- the field that was descending in
            #    the ligand arm.  int(), not string: "10" sorts before "9".
            int(r[IDX["auth_seq_id"]]),
            # 3. backbone before side chain, OXT last: PDB convention
            BACKBONE_RANK.get(r[IDX["label_atom_id"]], SIDECHAIN_RANK),
            # 4. original position, so the sort is stable within a rank and
            #    side-chain atoms keep their relative order
            i,
        )

    ordered = [r for _, r in sorted(enumerate(rows), key=key)]

    for n, r in enumerate(ordered, start=1):
        r[IDX["id"]] = str(n)
    return ordered


def write_cif(path, rows, data_name):
    """Minimal, self-consistent polymer mmCIF: entities, asyms, atom_site.
    """
    asyms = []
    for r in rows:
        a = r[IDX["label_asym_id"]]
        if a not in asyms:
            asyms.append(a)

    entity_of = {}
    for r in rows:
        entity_of[r[IDX["label_asym_id"]]] = r[IDX["label_entity_id"]]

    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("data_%s\n#\n" % data_name)
        fh.write("loop_\n_entity.id\n_entity.type\n_entity.src_method\n")
        for a in asyms:
            fh.write("%s polymer man\n" % entity_of[a])
        fh.write("#\n")
        fh.write("loop_\n_struct_asym.id\n_struct_asym.entity_id\n")
        for a in asyms:
            fh.write("%s %s\n" % (a, entity_of[a]))
        fh.write("#\n")
        fh.write("loop_\n")
        for name in FIELDS:
            fh.write("_atom_site.%s\n" % name)
        for r in rows:
            fh.write(" ".join(r) + "\n")
        fh.write("#\n")


def main():
    maps = json.load(open(MAPS, encoding="utf-8"))
    with open(MANIFEST, encoding="utf-8", newline="") as fh:
        ids = [r["pdb_id"] for r in csv.DictReader(fh)]

    problems = []
    written = 0
    pairs_checked = 0

    # Which seeds actually exist on disk, per complex. Discovered rather than
    # assumed: a seed whose jobs have not finished yet simply is not here, and
    # this script must stay usable mid-run rather than only after all 1230
    # predictions land.
    # Keyed (pdb, arm, seed) -> the directory name as it is on disk, and the
    # set of seeds actually present per complex. Discovered by listing rather
    # than by generating names from complexes.csv x seeds: a seed whose jobs
    # have not finished is simply absent, and this script has to stay usable
    # mid-run rather than only once all 1230 predictions have landed.
    run_dirs = {}
    seeds_present = {}
    for name in (sorted(os.listdir(PRED)) if os.path.isdir(PRED) else []):
        parsed = _runid.parse(name)
        if parsed:
            run_dirs[parsed] = name
            seeds_present.setdefault(parsed[0], set()).add(parsed[2])

    for pdb_id in ids:
      for seed in sorted(seeds_present.get(pdb_id, ()), key=lambda x: int(x)):
        # The arm pair is compared WITHIN one seed. Comparing chain seed 0
        # against ligand seed 3 would reintroduce sampling noise into the very
        # contrast the design exists to isolate.
        seqs = {}

        for arm in ("chain", "ligand"):
            run_dir = run_dirs.get((pdb_id, arm, seed))
            if run_dir is None:
                continue
            pattern = os.path.join(
                PRED, run_dir, "predictions", arm, "%s_model_*.cif" % arm,
            )
            for src in sorted(glob.glob(pattern)):
                m = re.search(r"_model_(\d+)\.cif$", src)
                model = m.group(1) if m else "0"
                label = "%s-%s-s%s model %s" % (pdb_id, arm, seed, model)
                try:
                    rows = read_atom_site(src)
                    if arm == "ligand":
                        if pdb_id not in maps:
                            raise ValueError("no atom map for %s" % pdb_id)
                        rows = remap(rows, maps[pdb_id]["atoms"], label)
                    if any(r[IDX["group_PDB"]] != "ATOM" for r in rows):
                        raise ValueError("HETATM survived the remap")
                except ValueError as exc:
                    problems.append(str(exc))
                    continue

                out_dir = os.path.join(DEST, _runid.dirname(pdb_id, arm, seed))
                os.makedirs(out_dir, exist_ok=True)
                out = os.path.join(out_dir, "model_%s.cif" % model)
                rows = canonicalise(rows)
                write_cif(out, rows, "%s_%s_%s" % (pdb_id, arm, model))
                written += 1

                back = read_atom_site(out)
                if back != rows:
                    problems.append("%s: round-trip through writer changed rows" % label)

                seqs.setdefault(arm, {})[model] = residue_sequence(
                    rows, PEPTIDE_ASYM
                )

        for model, lig_seq in sorted(seqs.get("ligand", {}).items()):
            ch_seq = seqs.get("chain", {}).get(model)
            if ch_seq is None:
                continue
            pairs_checked += 1

            if [n for _, n in ch_seq] != [n for _, n in lig_seq]:
                problems.append(
                    "%s model %s: remapped peptide sequence disagrees with the "
                    "chain arm\n      chain : %s\n      ligand: %s"
                    % (pdb_id, model,
                       "-".join(n for _, n in ch_seq),
                       "-".join(n for _, n in lig_seq))
                )

            elif [r for r, _ in ch_seq] != [r for r, _ in lig_seq]:
                problems.append(
                    "%s model %s: residue NUMBERING differs (chain %s..%s, "
                    "ligand %s..%s)" % (pdb_id, model, ch_seq[0][0],
                                        ch_seq[-1][0], lig_seq[0][0],
                                        lig_seq[-1][0])
                )

    print("wrote %d files to %s" % (written, os.path.relpath(DEST, ROOT)))
    print("  arm pairs sequence-checked  %d" % pairs_checked)
    for p in problems:
        print("  PROBLEM  %s" % p)
    if problems:
        return 1
    print("\nboth arms now carry identical annotation; the scorer reads one format.")
    print("OXT is still present in the ligand arm and the ambiguous-atom flags")
    print("still live in atom_maps.json -- both are the scorer's job.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
