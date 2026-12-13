#!/usr/bin/env python3
"""complexes.csv + smiles.csv -> the two Boltz YAMLs per complex.

WHERE IT SITS
    filter candidates      propedia csv  -> candidates.csv
    validate structures    mmCIF         -> complexes.csv
    generate SMILES        complexes.csv -> smiles.csv + atom_maps.json
 >> write inputs           both          -> runs/inputs/<pdb>/{chain,ligand}.yaml
    generate MSAs          one per receptor; must exist before predicting
    predict, then score    predictions   -> metrics

WHAT THE TWO ARMS ARE
    chain.yaml   the peptide declared as a protein chain
    ligand.yaml  the same peptide declared as a ligand SMILES

CONVENTIONS FIXED HERE
    * Chain IDs are normalised to A (receptor) and B (peptide) in both arms.
    * The receptor's MSA is a file path, identical in both arms.
    * No `properties: affinity` block
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_COMPLEXES = ROOT / "data" / "curated" / "complexes.csv"
DEFAULT_SMILES = ROOT / "data" / "curated" / "smiles.csv"
DEFAULT_OUT = ROOT / "runs" / "inputs"
DEFAULT_MSA_DIR = ROOT / "data" / "raw" / "msa"

RECEPTOR_ID = "A"
PEPTIDE_ID = "B"


def rel(p: Path) -> str:
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def msa_fingerprint(path: Path) -> str:
    """Short digest of an MSA file's contents.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def receptor_block(sequence: str, msa_path: Path) -> str:
    return (f"  - protein:\n"
            f"      id: {RECEPTOR_ID}\n"
            f"      sequence: {sequence}\n"
            f"      msa: {msa_path.as_posix()}\n")


def chain_arm(rec: str, peptide_seq: str) -> str:
    """Arm 1: the peptide is a protein chain.
    """
    return ("version: 1\n"
            "sequences:\n"
            + rec +
            f"  - protein:\n"
            f"      id: {PEPTIDE_ID}\n"
            f"      sequence: {peptide_seq}\n"
            f"      msa: empty\n")


def ligand_arm(rec: str, smiles: str) -> str:
    """Arm 2: the same peptide is a ligand SMILES.
    """
    if "'" in smiles:
        raise ValueError("SMILES contains a single quote; quoting would break")
    return ("version: 1\n"
            "sequences:\n"
            + rec +
            f"  - ligand:\n"
            f"      id: {PEPTIDE_ID}\n"
            f"      smiles: '{smiles}'\n")


def write_pair(out_dir: Path, rec: str, peptide_seq: str, smiles: str) -> dict:
    """Write both YAMLs, then verify from DISK that the receptor halves agree.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    chain_path = out_dir / "chain.yaml"
    ligand_path = out_dir / "ligand.yaml"

    for path, text in ((chain_path, chain_arm(rec, peptide_seq)),
                       (ligand_path, ligand_arm(rec, smiles))):
        with open(path, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)

    rec_bytes = rec.encode("utf-8")
    for path in (chain_path, ligand_path):
        if rec_bytes not in path.read_bytes():
            raise AssertionError(f"{path.name} does not contain the receptor block verbatim")

    return {"chain_yaml": rel(chain_path), "ligand_yaml": rel(ligand_path)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--complexes", type=Path, default=DEFAULT_COMPLEXES)
    ap.add_argument("--smiles", type=Path, default=DEFAULT_SMILES)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--msa-dir", type=Path, default=DEFAULT_MSA_DIR)
    ap.add_argument("--require-msa", action="store_true",
                    help="fail if a receptor MSA file is absent")
    args = ap.parse_args()

    for path, maker in ((args.complexes, "02_validate_structures.py"),
                        (args.smiles, "03_make_smiles.py")):
        if not path.exists():
            sys.exit(f"missing {path} -- run scripts/{maker} first")

    with open(args.complexes, newline="", encoding="utf-8") as fh:
        complexes = list(csv.DictReader(fh))
    with open(args.smiles, newline="", encoding="utf-8") as fh:
        smiles_by_pdb = {r["pdb_id"].upper(): r for r in csv.DictReader(fh) if r["gate"] == "OK"}

    # Write one pair of YAMLs per complex
    rows, n_missing_msa, n_skipped = [], 0, 0
    print(f"writing input pairs for {len(complexes)} complexes\n")

    for c in complexes:
        pdb_id = c["pdb_id"].upper()
        s = smiles_by_pdb.get(pdb_id)
        if s is None:
            n_skipped += 1
            print(f"  [--] {pdb_id}  no SMILES in {rel(args.smiles)} (gate failed or absent)")
            continue

        pep = c["observed_peptide_seq"].strip().upper()
        if s["peptide_seq"].strip().upper() != pep:
            n_skipped += 1
            print(f"  [--] {pdb_id}  peptide mismatch between manifests: "
                  f"{pep} vs {s['peptide_seq']}")
            continue

        msa_path = (args.msa_dir / f"{pdb_id}_{RECEPTOR_ID}.a3m").resolve()
        msa_ok = msa_path.exists()
        if not msa_ok:
            n_missing_msa += 1

        rec = receptor_block(c["observed_receptor_seq"].strip().upper(), msa_path)
        info = write_pair(args.out / pdb_id, rec, pep, s["smiles"])

        rows.append({
            "pdb_id": pdb_id,
            "peptide_seq": pep,
            "peptide_len": len(pep),
            "receptor_len": len(c["observed_receptor_seq"].strip()),
            # The crystal's own chain IDs, kept so the scoring step can map
            # Boltz's A/B back onto the reference structure.
            "crystal_peptide_chain": c["peptide_chain"],
            "crystal_receptor_chain": c["protein_chain"],
            "msa_path": msa_path.as_posix(),
            "msa_present": "yes" if msa_ok else "no",
            "msa_sha256": msa_fingerprint(msa_path) if msa_ok else "",
            "seen_unseen": c["seen_unseen"],
            **info,
        })
        flag = "" if msa_ok else "   (MSA MISSING)"
        print(f"  [OK] {pdb_id}  receptor {rows[-1]['receptor_len']:>3} aa, "
              f"peptide {len(pep):>2} aa{flag}")

    if not rows:
        sys.exit("no input pairs written")

    manifest = args.out / "manifest.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\nwrote {len(rows)} pairs ({2 * len(rows)} YAMLs), skipped {n_skipped}")
    print(f"  {rel(manifest)}")
    if n_missing_msa:
        print(f"\n  {n_missing_msa}/{len(rows)} receptor MSAs do not exist yet.")
        print(f"  Generate them into {rel(args.msa_dir)} and re-run with "
              f"--require-msa before predicting:")
        print(f"  both arms reference the SAME file, so it must be generated "
              f"ONCE per receptor and never regenerated per arm.")
        if args.require_msa:
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
