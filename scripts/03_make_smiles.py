#!/usr/bin/env python3
"""complexes.csv -> SMILES + RDKit-atom -> (residue, atom name) map, with a gate.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

import gemmi
from rdkit import Chem, RDLogger

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_IN = ROOT / "data" / "curated" / "complexes.csv"
DEFAULT_OUT = ROOT / "data" / "curated" / "smiles.csv"
DEFAULT_MAP = ROOT / "data" / "curated" / "atom_maps.json"

CIF_DIR = ROOT / "data" / "raw" / "rcsb"

# The four atoms every residue has, and the ones DockQ's components are computed
# on (iRMS over interface residues, LRMS over the peptide). Side-chain atoms may
# be ambiguous without consequence; these four may not, so they get checked
# separately
BACKBONE = ("N", "CA", "C", "O")
BACKBONE_SMARTS = Chem.MolFromSmarts("[NX3][CX4][CX3]=[OX1]")

RDLogger.DisableLog("rdApp.*")


def rel(p: Path) -> str:
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def one_letter(res_name: str) -> str:
    info = gemmi.find_tabulated_residue(res_name)
    return info.one_letter_code.upper() if info else "X"


def walk_backbone(mol: Chem.Mol) -> list[tuple[int, int, int, int]] | None:
    """Order the residues of an UNANNOTATED molecule by walking its backbone.

    Returns one (N, CA, C, O) atom-index tuple per residue, N-terminus first, or
    None if the molecule is not a single unbranched polypeptide.
    """
    # Find every N-CA-C=O unit. One per residue, in no particular order.
    units = mol.GetSubstructMatches(BACKBONE_SMARTS)
    if not units:
        return None

    # Residues are linked by one bond: C of residue i to N of residue i+1. To
    # follow those links, index the units by their own N and C atoms.
    n_of = {u[0]: u for u in units}     # N atom index -> its unit
    c_of = {u[2]: u for u in units}     # C atom index -> its unit

    nxt: dict[int, tuple] = {}          # unit (keyed by its N) -> following unit
    has_prev: set[int] = set()          # N atoms that some unit's C bonds to
    for c_idx, unit in c_of.items():
        for nb in mol.GetAtomWithIdx(c_idx).GetNeighbors():
            # A neighbour of this carbonyl C that is another unit's N is the
            # peptide bond to the next residue.
            if nb.GetIdx() in n_of and n_of[nb.GetIdx()] is not unit:
                nxt[unit[0]] = n_of[nb.GetIdx()]
                has_prev.add(nb.GetIdx())

    # The N-terminus is the one residue that nothing bonds into. Exactly one is
    # required: zero means a cycle (every residue has a predecessor), more than
    # one means several chains or a branch.
    starts = [u for u in units if u[0] not in has_prev]
    if len(starts) != 1:
        return None

    # Follow the links from the N-terminus to the end, refusing to revisit a
    # residue -- a lasso (linear tail into a cycle) has a unique start but would
    # otherwise loop here forever.
    ordered, seen = [], set()
    unit = starts[0]
    while unit is not None:
        if unit[0] in seen:
            return None
        seen.add(unit[0])
        ordered.append(unit)
        unit = nxt.get(unit[0])

    # Reaching the end must account for every residue found. Falling short means
    # the molecule has a second, disconnected fragment.
    return ordered if len(ordered) == len(units) else None


def ambiguous_atoms(mol: Chem.Mol) -> list[int]:
    """Side-chain ambiguity is recorded and handled downstream by symmetry-corrected
    RMSD, identically in both arms, whereas an ambiguous backbone atom is
    rejected outright because DockQ, iRMS and LRMS would be undefined.
    """
    ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    counts: dict[int, int] = {}
    for r in ranks:
        counts[r] = counts.get(r, 0) + 1
    # A shared rank means at least two atoms are interchangeable.
    return [i for i, r in enumerate(ranks) if counts[r] > 1]


def crystal_atoms(pdb_id: str, chain_id: str) -> dict[tuple[int, str], str] | None:
    """Heavy atoms of the crystal peptide, keyed by (residue index from 1, name).
    """
    path = CIF_DIR / f"{pdb_id}.cif.gz"
    if not path.exists():
        return None                     # 02 not run, or the cache was cleared
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        doc = gemmi.cif.read_string(fh.read())
    st = gemmi.make_structure_from_block(doc.sole_block())
    st.setup_entities()
    if len(st) == 0 or chain_id not in [c.name for c in st[0]]:
        return None
    
    poly = st[0][chain_id].get_polymer()

    out: dict[tuple[int, str], str] = {}
    for i, res in enumerate(poly, start=1):
        for atom in res:
            # Conformer A only -- the choice 02 recorded n_peptide_altloc_atoms
            if atom.altloc not in ("\0", "", "A"):
                continue
            # Hydrogens are dropped: at 0.95 A some of these structures model
            # them, and a SMILES-derived map has none (they are implicit).
            if atom.element == gemmi.Element("H"):
                continue
            out[(i, atom.name)] = res.name
    return out


def make_map(seq: str) -> tuple[bool, str, dict]:
    """Build the SMILES and the atom map for one peptide, and gate both.

    Returns (ok, reason, payload). Checks run cheapest-first and return on the
    first failure, as in 02.

    Step 1  build the molecule
    Step 2  does its residue annotation say what we asked for?   <- the map
    Step 3  does it follow the agreed conventions?                   <- the input
    Step 4  does it survive being written as a SMILES string?    <- what Boltz gets
    Step 5  independent backbone walk recovers the sequence      <- the real gate
    Step 6  which atom names are symmetry-ambiguous?             <- recorded
    """

    # --- 1. build the molecule -----------------------------------------------
    ref = Chem.MolFromSequence(seq)
    if ref is None:
        return False, "MolFromSequence returned None", {}
    if ref.GetNumAtoms() == 0:
        return False, "MolFromSequence produced an empty molecule", {}

    # --- 2. the residue annotation MolFromSequence attaches ----------------
    ref_info: list[tuple[int, str, str]] = []      # (res_num, res_name, atom_name)
    for atom in ref.GetAtoms():
        mi = atom.GetMonomerInfo()
        if mi is None:
            return False, f"no monomer info on atom {atom.GetIdx()}", {}
        ref_info.append((mi.GetResidueNumber(),
                         mi.GetResidueName().strip(),
                         mi.GetName().strip()))

    # Collapse to one name per residue number.
    res_names: dict[int, str] = {}
    for num, name, _ in ref_info:
        if res_names.setdefault(num, name) != name:
            return False, f"two residue names at position {num}", {}

    if sorted(res_names) != list(range(1, len(seq) + 1)):
        return False, (f"residue numbering {sorted(res_names)[:5]}... is not 1..{len(seq)}"), {}

    annotated = "".join(one_letter(res_names[i]) for i in range(1, len(seq) + 1))
    if annotated != seq:
        return False, f"annotation reads {annotated}, asked for {seq}", {}

    # --- 3. Agreed conventions -------------------------------------------------
    # We fix three things about the SMILES so that they cannot vary between
    # complexes or between arms: free termini, neutral protonation, and
    # explicit all-L stereochemistry. Termini are what MolFromSequence produces
    # (free amine, free acid, hence the OXT); the other two are checked here.

    # Neutral form
    charge = sum(a.GetFormalCharge() for a in ref.GetAtoms())
    if charge != 0:
        return False, f"net formal charge {charge:+d}, expected neutral", {}

    # Stereochemistry must be explicit on every alpha carbon
    Chem.AssignStereochemistry(ref, cleanIt=True, force=True)
    for atom in ref.GetAtoms():
        mi = atom.GetMonomerInfo()
        # Only alpha carbons are stereocentres here, and Gly's is not one: its
        # two hydrogens make it symmetric.
        if mi.GetName().strip() != "CA" or mi.GetResidueName().strip() == "GLY":
            continue
        if atom.GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED:
            return False, f"unset stereocentre at CA of residue {mi.GetResidueNumber()}", {}

    # --- 4. the string Boltz will actually receive -------------------------
    smiles = Chem.MolToSmiles(ref, isomericSmiles=True)

    # Safe to parse back? If not, the SMILES is not a well-defined object and 
    # Boltz cannot be expected to handle it.
    rt = Chem.MolFromSmiles(smiles)
    if rt is None:
        return False, "generated SMILES does not parse back", {}

    if Chem.MolToSmiles(rt, isomericSmiles=True) != smiles:
        return False, "canonical SMILES is not stable under a round trip", {}

    match = rt.GetSubstructMatch(ref, useChirality=True)
    if len(match) != ref.GetNumAtoms():
        return False, (f"round-tripped molecule matches only {len(match)}/{ref.GetNumAtoms()} atoms"), {}

    atom_map: dict[int, tuple[int, str, str]] = {}
    for ref_idx, rt_idx in enumerate(match):
        atom_map[rt_idx] = ref_info[ref_idx]

    if len(atom_map) != rt.GetNumAtoms():
        return False, "atom correspondence is not one-to-one", {}

    # --- 5. the independent read-back -----------------------------------------
    # Steps 1-4 all consult ref's annotation, so on their own they only confirm
    # that RDKit agrees with itself. This step does not: it walks rt's backbone
    # using nothing but bonds, then reads the sequence off the map in the order
    # the walk produced. Agreement proves the map's residue numbers are the
    # chemical chain order and not an accident of atom indexing.
    walk = walk_backbone(rt)
    if walk is None:
        return False, "backbone walk failed: not one unbranched polypeptide", {}

    if len(walk) != len(seq):
        return False, f"backbone walk found {len(walk)} residues, expected {len(seq)}", {}

    recovered = ""
    # pos counts along the chain from the N-terminus, as the walk found it.
    for pos, (n_i, ca_i, c_i, o_i) in enumerate(walk, start=1):
        # (a) all four atoms of one backbone unit must belong to one residue --
        #     otherwise the map has split a residue across two numbers.
        nums = {atom_map[i][0] for i in (n_i, ca_i, c_i, o_i)}
        if len(nums) != 1:
            return False, f"backbone unit {pos} spans residues {sorted(nums)}", {}
        # (b) and that residue number must equal the position along the chain.
        #     This is the assertion the whole step exists for.
        num = nums.pop()
        if num != pos:
            return False, (f"backbone position {pos} maps to residue {num}: the map's numbering is not the chain order"), {}
        # (c) the four atoms must be named N, CA, C, O. Confirms the SMARTS
        #     matched the backbone in the order the pattern is written, which is
        #     what lets future steps pull backbone atoms out by name for iRMS 
        #     and LRMS.
        names = {atom_map[i][2] for i in (n_i, ca_i, c_i, o_i)}
        if names != set(BACKBONE):
            return False, f"residue {pos} backbone named {sorted(names)}", {}
        recovered += one_letter(atom_map[n_i][1])

    # The payoff: the sequence read back out of the bond graph, via the map, is
    # the sequence that went in.
    if recovered != seq:
        return False, f"backbone walk recovered {recovered}, expected {seq}", {}

    # --- 6. symmetry, recorded not rejected --------------------------------
    amb = ambiguous_atoms(rt)

    # Backbone atoms are the exception.
    amb_backbone = [i for i in amb if atom_map[i][2] in BACKBONE]
    if amb_backbone:
        spots = sorted({(atom_map[i][0], atom_map[i][2]) for i in amb_backbone})
        return False, f"backbone atoms are symmetry-ambiguous: {spots[:4]}", {}

    # Everything the rest of the pipeline needs. The atom list is emitted in
    # SMILES order (idx 0..n-1) with each atom's element alongside its residue
    # and name, so we can sanity-check the element sequence against Boltz's
    # output before trusting the names.
    return True, "", {
        "smiles": smiles,
        "n_atoms": rt.GetNumAtoms(),
        "n_ambiguous_atoms": len(amb),
        "atom_map": [
            {"idx": i,
             "element": rt.GetAtomWithIdx(i).GetSymbol(),
             "res_num": atom_map[i][0],
             "res_name": atom_map[i][1],
             "atom_name": atom_map[i][2],
             "ambiguous": i in set(amb)}
            for i in range(rt.GetNumAtoms())
        ],
    }


def check_against_crystal(payload: dict, pdb_id: str, chain_id: str) -> dict:
    """Does the map cover every heavy atom the crystal actually modelled?
    """
    crystal = crystal_atoms(pdb_id, chain_id)
    if crystal is None:
        return {"crystal_checked": "no", "n_crystal_atoms": "",
                "n_unmatched_crystal": "", "unmatched_crystal": ""}

    # Both sides are keyed (residue number from 1, PDB atom name)
    keys = {(a["res_num"], a["atom_name"]) for a in payload["atom_map"]}
    missing = sorted(k for k in crystal if k not in keys)
    return {
        "crystal_checked": "yes",
        "n_crystal_atoms": len(crystal),
        "n_unmatched_crystal": len(missing),
        # First few only -- enough to diagnose, short enough for a CSV cell.
        "unmatched_crystal": ";".join(f"{r}:{n}" for r, n in missing[:8]),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--complexes", type=Path, default=DEFAULT_IN)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--maps", type=Path, default=DEFAULT_MAP)
    # Lets a sequence be gated without a crystal to compare against: the 
    # disulfide screen removes every Cys peptide from the set, so free-thiol 
    # handling has to be exercised some other way.
    # Verified with GRCTKSIPPICFP (4XOJ's, the cyclic one -- passes as free
    # thiols) and ACDEFGHIKLMNPQRSTVWY (all 20 residue types).
    ap.add_argument("--seq", action="append", default=[],
                    help="extra sequence to gate without a crystal, e.g. the "
                         "Cys-containing peptide the disulfide screen removes")
    args = ap.parse_args()

    if not args.complexes.exists():
        sys.exit(f"missing {args.complexes} -- run scripts/02_validate_structures.py first")

    with open(args.complexes, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    jobs = [(r["pdb_id"].upper(), r["peptide_chain"].strip(),
             r["observed_peptide_seq"].strip().upper()) for r in rows]

    jobs += [("-", "", s.strip().upper()) for s in args.seq]
    if not jobs:
        sys.exit("nothing to do: no rows in the manifest and no --seq given")

    print(f"generating SMILES for {len(jobs)} peptides\n")

    out_rows, maps, n_fail = [], {}, 0
    for pdb_id, chain_id, seq in jobs:
        ok, reason, payload = make_map(seq)
        record = {"pdb_id": pdb_id, "peptide_chain": chain_id,
                  "peptide_seq": seq, "peptide_len": len(seq)}

        if not ok:
            n_fail += 1
            out_rows.append({
                    **record,
                    "smiles": "",
                    "n_atoms": "",
                    "n_ambiguous_atoms": "",
                    "crystal_checked": "",
                    "n_crystal_atoms": "",
                    "n_unmatched_crystal": "",
                    "unmatched_crystal": "",
                    "gate": "FAIL",
                    "reason": reason})
            print(f"  [--] {pdb_id:<5} {seq}\n       {reason}")
            continue

        xtal = ({"crystal_checked": "no", "n_crystal_atoms": "",
                 "n_unmatched_crystal": "", "unmatched_crystal": ""}
                if pdb_id == "-" else
                check_against_crystal(payload, pdb_id, chain_id))

        out_rows.append({
            **record,
            "smiles": payload["smiles"],
            "n_atoms": payload["n_atoms"],
            "n_ambiguous_atoms": payload["n_ambiguous_atoms"],
            **xtal,
            "gate": "OK",
            "reason": ""})

        maps[pdb_id if pdb_id != "-" else f"SEQ:{seq}"] = {
            "peptide_seq": seq,
            "smiles": payload["smiles"],
            "atoms": payload["atom_map"],
        }

        note = f"{payload['n_atoms']:>3} atoms, {payload['n_ambiguous_atoms']:>2} ambiguous"
        if xtal["crystal_checked"] == "yes":
            note += (f", crystal {xtal['n_crystal_atoms']} atoms, {xtal['n_unmatched_crystal']} unmatched")
            if xtal["n_unmatched_crystal"]:
                note += f" ({xtal['unmatched_crystal']})"
        print(f"  [OK] {pdb_id:<5} {seq}\n       {note}")

    # Write outputs. The CSV is for inspection and the JSON is for downstream
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    args.maps.write_text(json.dumps(maps, indent=1), encoding="utf-8")

    # Report
    n_ok = len(out_rows) - n_fail

    unmatched = sum(1 for r in out_rows
                    if r["gate"] == "OK" and r["n_unmatched_crystal"] not in ("", 0))
    print(f"\ngate passed {n_ok} / failed {n_fail}")
    if unmatched:
        print(f"  {unmatched} with crystal atoms the map cannot name -- investigate before scoring")
    print(f"  {rel(args.out)}")
    print(f"  {rel(args.maps)}")

    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())