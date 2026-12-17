#!/usr/bin/env python3
"""Score both arms against the crystal through ONE code path.
RMSD & DockQ, applied identically to a chain-arm file and a 
ligand-arm file that 08_remap_ligand.py which are structurally
interchangeable.

METRICS
------------------------------------------
receptor_ca_rmsd    Control Variable
peptide_rmsd_bb     Primary Endpoint.  Superpose on the receptor, then
                    measure the peptide backbone.
peptide_rmsd_all    

dockq / fnat /      Benchmarks
irms / lrms         
*_capri             
"""

import csv
import glob
import json
import os
import re
import sys

import gemmi
import numpy as np

from DockQ.DockQ import load_PDB, run_on_all_native_interfaces

import _runid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCORING = os.path.join(ROOT, "runs", "scoring")
RCSB = os.path.join(ROOT, "data", "raw", "rcsb")
MANIFEST = os.path.join(ROOT, "data", "curated", "complexes.csv")
NATIVE_DIR = os.path.join(SCORING, "_native")
DOCKQ_DIR = os.path.join(SCORING, "_dockq")
OUT = os.path.join(ROOT, "results", "geometry.csv")

RECEPTOR = "A"
PEPTIDE = "B"

BACKBONE = ("N", "CA", "C", "O")
DROP_ATOMS = {"OXT"}

CONTACT_CUTOFF = 4.5

UNKNOWN_RESIDUE = "UNK"

# Chemically equivalent atom pairs, by residue type. 
# Applied as a unit
SYMMETRIC = {
    "ASP": [[("OD1", "OD2")]],
    "GLU": [[("OE1", "OE2")]],
    "ARG": [[("NH1", "NH2")]],
    "LEU": [[("CD1", "CD2")]],
    "VAL": [[("CG1", "CG2")]],
    "PHE": [[("CD1", "CD2"), ("CE1", "CE2")]],
    "TYR": [[("CD1", "CD2"), ("CE1", "CE2")]],
}


def load_chains(path):
    """{chain: [(res_name, {atom_name: np.array([x,y,z])}), ...]} in order.
    """
    st = gemmi.read_structure(path)
    st.setup_entities()
    out = {}
    for chain in st[0]:
        residues = []
        for res in chain:
            atoms = {}
            for atom in res:
                if atom.name in DROP_ATOMS:
                    continue
                if atom.element == gemmi.Element("H"):
                    continue

                atoms.setdefault(
                    atom.name, np.array([atom.pos.x, atom.pos.y, atom.pos.z])
                )
            residues.append((res.name, atoms))
        out[chain.name] = residues
    return out


def build_native(pdb_id, rec_chain, pep_chain):
    """Clean the deposited crystal down to two chains named A and B.
    """
    out = os.path.join(NATIVE_DIR, "%s.cif" % pdb_id)
    if os.path.exists(out):
        return out

    st = gemmi.read_structure(os.path.join(RCSB, "%s.cif.gz" % pdb_id))
    st.setup_entities()

    # Keep model 1 only
    while len(st) > 1:
        del st[1]

    # Order matters
    st.remove_alternative_conformations()
    st.remove_hydrogens()
    st.remove_waters()
    st.remove_ligands_and_waters()

    for name in [c.name for c in st[0]]:
        if name not in {rec_chain, pep_chain}:
            st[0].remove_chain(name)

    # Rename by iterating over the chain objects
    mapping = {rec_chain: RECEPTOR, pep_chain: PEPTIDE}
    for chain in st[0]:
        chain.name = mapping[chain.name]

    st.setup_entities()
    os.makedirs(NATIVE_DIR, exist_ok=True)
    st.make_mmcif_document().write_file(out)
    return out


def check_correspondence(model_res, native_res, label):
    """Assert model residue i is native residue i.
    """
    if len(model_res) != len(native_res):
        return ("%s: %d residues in model, %d in crystal" % (
            label, len(model_res), len(native_res)), 0)
    n_unknown = sum(1 for m, _n in zip(model_res, native_res)
                    if m[0] == UNKNOWN_RESIDUE)
    bad = [
        i for i, (m, n) in enumerate(zip(model_res, native_res))
        if m[0] != n[0] and m[0] != UNKNOWN_RESIDUE
    ]
    if bad:
        i = bad[0]
        return ("%s: residue %d is %s in model, %s in crystal" % (
            label, i + 1, model_res[i][0], native_res[i][0]), n_unknown)
    return None, n_unknown


def common_atoms(residue_lists):
    """Per residue index, the atom names present in every given structure.
    """
    shared = []
    for atoms_per_structure in zip(*residue_lists):
        names = set(atoms_per_structure[0][1])
        for _, atoms in atoms_per_structure[1:]:
            names &= set(atoms)
        shared.append(names)
    return shared


def direction_check(moved_peptide, native_peptide, shared):
    """Is the peptide threaded N-to-C the right way round?
    Returns (reversed_is_better, forward_rmsd, reversed_rmsd).
    """
    bb = set(BACKBONE)
    fwd_m, fwd_n = [], []
    for (_mn, m_atoms), (_nn, n_atoms), names in zip(
            moved_peptide, native_peptide, shared):
        for atom in sorted(names & bb):
            if atom in m_atoms and atom in n_atoms:
                fwd_m.append(m_atoms[atom])
                fwd_n.append(n_atoms[atom])
    if not fwd_m:
        return False, float("nan"), float("nan")

    rev_m, rev_n = [], []
    n_res = len(moved_peptide)
    for i, ((_mn, m_atoms), names) in enumerate(zip(moved_peptide, shared)):
        j = n_res - 1 - i
        if not 0 <= j < len(native_peptide):
            continue
        _nn, n_atoms = native_peptide[j]
        for atom in sorted(names & bb):
            if atom in m_atoms and atom in n_atoms:
                rev_m.append(m_atoms[atom])
                rev_n.append(n_atoms[atom])

    def rmsd(a, b):
        a, b = np.asarray(a), np.asarray(b)
        return float(np.sqrt(((a - b) ** 2).sum(axis=1).mean()))

    forward = rmsd(fwd_m, fwd_n)
    reverse = rmsd(rev_m, rev_n) if rev_m else float("nan")
    return (reverse < forward), forward, reverse


def contact_residues(receptor_res, peptide_res, cutoff=CONTACT_CUTOFF):
    """Indices of receptor residues with any heavy atom within `cutoff`.

    Returns a set of positional indices into receptor_res, not residue
    numbers, because model and crystal number their residues differently and
    position is the correspondence everywhere else in this script.
    """
    touched = set()
    peptide_xyz = [xyz for _name, atoms in peptide_res for xyz in atoms.values()]
    if not peptide_xyz:
        return touched
    peptide_xyz = np.asarray(peptide_xyz)
    cutoff_sq = cutoff * cutoff
    for i, (_name, atoms) in enumerate(receptor_res):
        if not atoms:
            continue
        rec = np.asarray(list(atoms.values()))

        d2 = ((rec[:, None, :] - peptide_xyz[None, :, :]) ** 2).sum(axis=2)
        if d2.min() <= cutoff_sq:
            touched.add(i)
    return touched


def contact_overlap(model_set, native_set):
    """Jaccard / precision / recall of predicted contacts against the crystal.

      precision  of the residues the model says are contacted, how many are
      recall     of the residues really contacted, how many the model found
      jaccard    the symmetric summary
    """
    if not native_set and not model_set:
        return 1.0, 1.0, 1.0
    inter = len(model_set & native_set)
    union = len(model_set | native_set)
    jaccard = inter / union if union else float("nan")
    precision = inter / len(model_set) if model_set else 0.0
    recall = inter / len(native_set) if native_set else float("nan")
    return jaccard, precision, recall


def kabsch(mobile, fixed):
    """Rotation+translation putting `mobile` onto `fixed`, least squares.
    """
    mc = mobile.mean(axis=0)
    fc = fixed.mean(axis=0)
    u, _s, vt = np.linalg.svd(np.dot((mobile - mc).T, (fixed - fc)))
    d = np.sign(np.linalg.det(np.dot(vt.T, u.T)))
    rot = np.dot(vt.T, np.dot(np.diag([1.0, 1.0, d]), u.T))
    return rot, mc, fc


def apply_transform(coords, rot, mc, fc):
    return np.dot(coords - mc, rot.T) + fc


def symmetric_rmsd(model_res, native_res, shared, names_filter=None):
    """RMSD over `shared` atoms, resolving symmetry residue by residue.

    `model_res` must already be in the crystal's frame (superposed).
    """
    sq = 0.0
    n = 0
    for (m_name, m_atoms), (_n_name, n_atoms), names in zip(
            model_res, native_res, shared):
        if names_filter is not None:
            names = names & names_filter
        if not names:
            continue

        def total(swaps):
            """Squared deviation for this residue under one swap assignment."""
            acc = 0.0
            count = 0
            for atom in names:
                # look the model atom up under its swapped partner if this
                # assignment swaps it; the crystal is never altered
                source = swaps.get(atom, atom)
                if source not in m_atoms:
                    continue
                acc += float(np.sum((m_atoms[source] - n_atoms[atom]) ** 2))
                count += 1
            return acc, count

        best = total({})
        for group in SYMMETRIC.get(m_name, []):
            flat = [a for pair in group for a in pair]
            if not all(a in names and a in m_atoms for a in flat):
                continue
            swaps = {}
            for a, b in group:
                swaps[a] = b
                swaps[b] = a
            candidate = total(swaps)

            if candidate[0] < best[0]:
                best = candidate
        sq += best[0]
        n += best[1]
    return (float(np.sqrt(sq / n)) if n else float("nan")), n


def write_dockq_input(path, src_chains, out_path):
    """Copy a structure with OXT removed, for DockQ to read.
    """
    st = gemmi.read_structure(path)
    st.setup_entities()
    while len(st) > 1:
        del st[1]
    for chain in st[0]:
        for res in chain:
            for atom in [a.name for a in res]:
                if atom in DROP_ATOMS:
                    res.remove_atom(atom, "*", gemmi.Element("X"))
    st.setup_entities()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    st.make_mmcif_document().write_file(out_path)
    return out_path


def run_dockq(model_path, native_path):
    """DockQ under both standard and CAPRI-peptide thresholds.
    """
    out = {}
    native = load_PDB(native_path, chains=[RECEPTOR, PEPTIDE])
    model = load_PDB(model_path, chains=[RECEPTOR, PEPTIDE])
    for capri, suffix in ((False, ""), (True, "_capri")):
        res, _total = run_on_all_native_interfaces(
            model, native, chain_map={RECEPTOR: RECEPTOR, PEPTIDE: PEPTIDE},
            capri_peptide=capri,
        )
        # exactly one interface: there are only two chains
        if not res:
            continue
        v = list(res.values())[0]
        out["dockq" + suffix] = v["DockQ"]
        out["fnat" + suffix] = v["fnat"]
        out["irms" + suffix] = v["iRMSD"]
        out["lrms" + suffix] = v["LRMSD"]
    return out


def main():
    with open(MANIFEST, encoding="utf-8", newline="") as fh:
        manifest = {r["pdb_id"]: r for r in csv.DictReader(fh)}

    rows = []
    problems = []   # fatal for the complex concerned
    notes = []      # recorded, scored anyway

    for pdb_id, meta in manifest.items():
        native_path = build_native(
            pdb_id, meta["protein_chain"], meta["peptide_chain"])
        native = load_chains(native_path)
        if RECEPTOR not in native or PEPTIDE not in native:
            problems.append("%s: crystal lacks chain A or B after cleaning" % pdb_id)
            continue

        # --- gather every model of every arm before scoring any of them -----
        loaded = {}
        for arm in ("chain", "ligand"):
            # One glob per arm across ALL seeds. Each (seed, model) is scored
            # as its own row; combining seeds (best-of-5) is the analysis
            # step's job, not the measurement's.
            for d in sorted(glob.glob(
                    os.path.join(SCORING, "%s-%s-s*" % (pdb_id, arm)))):
              parsed = _runid.parse(os.path.basename(d))
              if parsed is None:
                  continue
              seed = parsed[2]
              for path in sorted(glob.glob(os.path.join(d, "model_*.cif"))):
                m = re.search(r"model_(\d+)\.cif$", path)
                model_id = m.group(1) if m else "0"
                label = "%s-%s-s%s model %s" % (pdb_id, arm, seed, model_id)
                chains = load_chains(path)
                err_pep, unk_pep = check_correspondence(
                    chains.get(PEPTIDE, []), native[PEPTIDE], label + " peptide")
                err_rec, unk_rec = check_correspondence(
                    chains.get(RECEPTOR, []), native[RECEPTOR], label + " receptor")
                if err_pep or err_rec:
                    problems.append(err_pep or err_rec)
                    continue
                if unk_pep or unk_rec:
                    notes.append(
                        "%s: modified residues modelled as UNK -- receptor %d, "
                        "peptide %d" % (label, unk_rec, unk_pep))
                # SEED IS PART OF THE KEY. Without it all five seeds write to
                # one slot, s0-s3 are overwritten by s4, and the script reports
                # 246 rows instead of 1230 while looking entirely healthy -- the
                # per-seed NOTE lines still print, because they are emitted
                # above this line.
                loaded[(arm, seed, model_id)] = (path, chains, unk_rec, unk_pep)

        if not loaded:
            problems.append("%s: no scoreable models" % pdb_id)
            continue

        # atom sets shared by the crystal and EVERY arm/model of this complex
        pep_shared = common_atoms(
            [native[PEPTIDE]] + [v[1][PEPTIDE] for v in loaded.values()])
        rec_shared = common_atoms(
            [native[RECEPTOR]] + [v[1][RECEPTOR] for v in loaded.values()])

        native_contacts = contact_residues(native[RECEPTOR], native[PEPTIDE])

        native_ca = np.array([
            atoms["CA"] for (_n, atoms), names in zip(native[RECEPTOR], rec_shared)
            if "CA" in names
        ])

        # `seed` is unpacked here, not inherited from the loader loop above:
        # that variable survives the loop holding only the last seed seen, so
        # every row would be stamped with it.
        for (arm, seed, model_id), (path, chains, unk_rec, unk_pep) in sorted(
                loaded.items(), key=lambda kv: (kv[0][0], int(kv[0][1]), kv[0][2])):
            model_ca = np.array([
                atoms["CA"] for (_n, atoms), names in zip(chains[RECEPTOR], rec_shared)
                if "CA" in names
            ])
            rot, mc, fc = kabsch(model_ca, native_ca)

            # move the whole model into the crystal's frame, once
            moved = {}
            for chain_id in (RECEPTOR, PEPTIDE):
                moved[chain_id] = [
                    (name, {a: apply_transform(xyz, rot, mc, fc)
                            for a, xyz in atoms.items()})
                    for name, atoms in chains[chain_id]
                ]

            # control: did the receptor itself move between arms?
            rec_rmsd, _ = symmetric_rmsd(
                moved[RECEPTOR], native[RECEPTOR], rec_shared,
                names_filter={"CA"})
            # primary endpoint, and the all-atom companion
            bb_rmsd, n_bb = symmetric_rmsd(
                moved[PEPTIDE], native[PEPTIDE], pep_shared,
                names_filter=set(BACKBONE))
            all_rmsd, n_all = symmetric_rmsd(
                moved[PEPTIDE], native[PEPTIDE], pep_shared)

            row = {
                "pdb_id": pdb_id,
                "arm": arm,
                "seed": seed,
                "model": model_id,
                "seen_unseen": meta.get("seen_unseen", ""),
                "peptide_len": meta.get("peptide_size", ""),
                "receptor_ca_rmsd": round(rec_rmsd, 4),
                "peptide_rmsd_bb": round(bb_rmsd, 4),
                "peptide_rmsd_all": round(all_rmsd, 4),
                "n_atoms_bb": n_bb,
                "n_atoms_all": n_all,
                "unk_receptor": unk_rec,
                "unk_peptide": unk_pep,
            }

            # Computed on the UNMOVED model: see contact_residues.
            jac, prec, rec = contact_overlap(
                contact_residues(chains[RECEPTOR], chains[PEPTIDE]),
                native_contacts)
            row["contact_jaccard"] = round(jac, 4)
            row["contact_precision"] = round(prec, 4)
            row["contact_recall"] = round(rec, 4)

            # chain-direction diagnostic: explains large RMSD outliers
            rev, fwd_r, rev_r = direction_check(
                moved[PEPTIDE], native[PEPTIDE], pep_shared)
            row["reversed"] = int(rev)
            row["rmsd_reversed"] = round(rev_r, 4)
            try:
                stripped = write_dockq_input(
                    path, chains,
                    os.path.join(DOCKQ_DIR, "%s-%s-s%s-%s.cif"
                                 % (pdb_id, arm, seed, model_id)))
                row.update(run_dockq(stripped, native_path))
            except Exception as exc:
                problems.append("%s-%s-s%s model %s: DockQ failed: %s: %s"
                                % (pdb_id, arm, seed, model_id,
                                   type(exc).__name__, exc))
            rows.append(row)

    cols = ["pdb_id", "arm", "seed", "model", "seen_unseen", "peptide_len",
            "receptor_ca_rmsd", "peptide_rmsd_bb", "peptide_rmsd_all",
            "n_atoms_bb", "n_atoms_all", "unk_receptor", "unk_peptide",
            "contact_jaccard", "contact_precision", "contact_recall",
            "reversed", "rmsd_reversed",
            "dockq", "fnat", "irms", "lrms",
            "dockq_capri", "fnat_capri", "irms_capri", "lrms_capri"]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print("wrote %s" % os.path.relpath(OUT, ROOT))
    print("  scored          %d" % len(rows))
    print("  complexes       %d" % len({r["pdb_id"] for r in rows}))
    print("  with DockQ      %d" % sum(1 for r in rows if "dockq" in r))
    for n in notes:
        print("  NOTE     %s" % n)
    for p in problems:
        print("  PROBLEM  %s" % p)

    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
