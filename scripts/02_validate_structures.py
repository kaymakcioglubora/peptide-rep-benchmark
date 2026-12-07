#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import sys
import urllib.error
import urllib.request
from pathlib import Path

import gemmi

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_IN = ROOT / "data" / "curated" / "candidates.csv"
DEFAULT_OUT = ROOT / "data" / "curated" / "complexes.csv"
DEFAULT_REJ = ROOT / "data" / "curated" / "rejected.csv"
CIF_DIR = ROOT / "data" / "raw" / "rcsb"

RCSB_CIF = "https://files.rcsb.org/download/{pdb_id}.cif.gz"
# Generic UA: no personal or project identifying details.
UA = {"User-Agent": "peptide-benchmark-curation/0.1"}

# Minimum fraction of the peptide's SEQRES that must be observed.
MIN_PEPTIDE_COVERAGE = 0.80

# Peptide length bounds re-checked AFTER truncation to the observed segment.
MIN_PEP_LEN, MAX_PEP_LEN = 5, 25

# Longest C-N distance still counted as a peptide bond. Real bonds are ~1.33 A;
# a chain break leaves several A of empty space, so nothing lands near 1.5.
MAX_PEPTIDE_BOND = 1.5


def rel(p: Path) -> str:
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def fetch_cif(pdb_id: str) -> Path | None:
    CIF_DIR.mkdir(parents=True, exist_ok=True)
    dest = CIF_DIR / f"{pdb_id}.cif.gz"
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    url = RCSB_CIF.format(pdb_id=pdb_id)
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        if not data:
            return None
        dest.write_bytes(data)
        return dest
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError):
        return None


def validate(row: dict, cif_path: Path) -> tuple[bool, str, dict]:
    pep_ch, rec_ch = row["peptide_chain"].strip(), row["protein_chain"].strip()

    with gzip.open(cif_path, "rt", encoding="utf-8", errors="replace") as fh:
        doc = gemmi.cif.read_string(fh.read())
    st = gemmi.make_structure_from_block(doc.sole_block())
    st.setup_entities()
    
    if len(st) == 0:
        return False, "no model in file", {}
    model = st[0]

    # Locate chains
    poly = {ch.name: ch.get_polymer() for ch in model
            if len(ch.get_polymer()) > 0}
    if pep_ch not in poly:
        return False, f"peptide chain {pep_ch} not a polymer in model", {}
    if rec_ch not in poly:
        return False, f"receptor chain {rec_ch} not a polymer in model", {}

    n_poly = len(poly)
    pep, rec = poly[pep_ch], poly[rec_ch]

    # One-letter sequences of what is actually MODELLED (has coordinates),
    # as opposed to what the construct contained.
    obs_pep = gemmi.one_letter_code(pep.extract_sequence())
    obs_rec = gemmi.one_letter_code(rec.extract_sequence())

    # entity.full_sequence is SEQRES vs the polymer is what was actually modelled.
    full_pep = ""
    for ent in st.entities:
        if pep_ch in ent.subchains or any(
            sc.startswith(pep_ch) for sc in ent.subchains
        ):
            if ent.full_sequence:
                full_pep = gemmi.one_letter_code(
                    [gemmi.Entity.first_mon(m) for m in ent.full_sequence]
                )
            break

    seqres_len = len(full_pep) if full_pep else len(obs_pep)
    coverage = len(obs_pep) / seqres_len if seqres_len else 0.0
    if coverage < MIN_PEPTIDE_COVERAGE:
        kind = (
            "fragment of a longer chain" 
            if seqres_len > MAX_PEP_LEN 
            else "peptide poorly resolved")
        
        return False, (f"{kind}: observed {len(obs_pep)}/{seqres_len} SEQRES "
                       f"= {coverage:.0%} < {MIN_PEPTIDE_COVERAGE:.0%}"), {}

    if not (MIN_PEP_LEN <= len(obs_pep) <= MAX_PEP_LEN):
        return False, (f"observed peptide length {len(obs_pep)} outside "
                       f"{MIN_PEP_LEN}-{MAX_PEP_LEN} after truncation"), {}

    # Check for chain breaks in the peptide: C-N distance between consecutive residues.
    residues = list(pep)
    for a_res, b_res in zip(residues, residues[1:]):
        c = next((a for a in a_res if a.name == "C"), None)
        n = next((a for a in b_res if a.name == "N"), None)
        if c is None or n is None:
            return False, (f"missing backbone C/N between "
                           f"{a_res.name}{a_res.seqid.num} and "
                           f"{b_res.name}{b_res.seqid.num}"), {}
        d = c.pos.dist(n.pos)
        if d > MAX_PEPTIDE_BOND:
            return False, (f"chain break between {a_res.name}{a_res.seqid.num} "
                           f"and {b_res.name}{b_res.seqid.num}: C-N {d:.2f} A"), {}

    # Check observed sequence against Propedia's record.
    prop_pep = row["peptide_seq"].strip().upper()
    if obs_pep.upper() != prop_pep:
        return False, (f"peptide seq mismatch: structure {obs_pep} "
                       f"vs propedia {prop_pep}"), {}

    # Check 1:1 complexes
    if n_poly != 2:
        return False, f"{n_poly} polymer chains in model (want exactly 2)", {}

    # Reject if the peptide has multiple conformers (altlocs) for the same residue
    by_seqid: dict[int, set[str]] = {}
    for res in pep:
        by_seqid.setdefault(res.seqid.num, set()).add(res.name)
    hetero = {k: v for k, v in by_seqid.items() if len(v) > 1}
    if hetero:
        pos, names = next(iter(hetero.items()))
        return False, (f"microheterogeneity at residue {pos}: "
                       f"{'/'.join(sorted(names))}"), {}

    # Recorded, not rejected: downstream code must know to take conformer A.
    n_altloc = sum(1 for res in pep for a in res if a.altloc not in ("\0", ""))

    # Exclude disulfide bonds: intra-peptide (cyclic) or peptide-receptor (covalent)
    def sg_atoms(chain):
        return [(r.seqid.num, a.pos) for r in chain
                for a in r if r.name == "CYS" and a.name == "SG"]

    pep_sg, rec_sg = sg_atoms(pep), sg_atoms(rec)
    for i, (n1, p1) in enumerate(pep_sg):       # intra-peptide: cyclic
        for n2, p2 in pep_sg[i + 1:]:
            if p1.dist(p2) < 2.5:
                return False, (f"intra-peptide disulfide Cys{n1}-Cys{n2} "
                               f"({p1.dist(p2):.2f} A): cyclic, out of scope"), {}
    for n1, p1 in pep_sg:                       # peptide-receptor: covalent
        for n2, p2 in rec_sg:
            if p1.dist(p2) < 2.5:
                return False, (f"peptide-receptor disulfide Cys{n1}-Cys{n2} "
                               f"({p1.dist(p2):.2f} A): covalent complex"), {}

    return True, "", {
        "observed_peptide_seq": obs_pep,
        "peptide_seqres_len": seqres_len,
        "peptide_coverage": f"{coverage:.3f}",
        "peptide_truncated": "yes" if len(obs_pep) < seqres_len else "no",
        "observed_receptor_seq": obs_rec,
        "observed_receptor_len": len(obs_rec),
        "n_polymer_chains": n_poly,
        "n_peptide_altloc_atoms": n_altloc,
        "peptide_resnum_start": residues[0].seqid.num if residues else "",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", type=Path, default=DEFAULT_IN)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--rejected", type=Path, default=DEFAULT_REJ)
    ap.add_argument("--keep", type=int, default=10, help="stop after N validated")
    args = ap.parse_args()

    if not args.candidates.exists():
        sys.exit(f"missing {args.candidates} -- run scripts/01_filter_propedia.py first")

    with open(args.candidates, newline="", encoding="utf-8") as fh:
        cands = list(csv.DictReader(fh))

    accepted, rejected = [], []
    print(f"validating up to {len(cands)} candidates, keeping {args.keep}\n")

    for row in cands:
        if len(accepted) >= args.keep:
            break
        pdb_id = row["pdb_id"].upper()
        cif = fetch_cif(pdb_id)
        if cif is None:
            rejected.append({**row, "exclude_reason": "mmCIF download failed"})
            print(f"  [--] {pdb_id}  download failed")
            continue
        try:
            ok, reason, extras = validate(row, cif)
        except Exception as exc:
            ok, reason, extras = False, f"parse error: {type(exc).__name__}: {exc}", {}

        if ok:
            accepted.append({**row, **extras})
            print(f"  [OK] {pdb_id}  {row['peptide_chain']}/{row['protein_chain']}  "
                  f"pep={extras['observed_peptide_seq']}  "
                  f"({row['seen_unseen']}, {row['resolution']} A)")
        else:
            rejected.append({**row, "exclude_reason": reason})
            print(f"  [--] {pdb_id}  {reason}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if accepted:
        with open(args.out, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(accepted[0].keys()))
            w.writeheader()
            w.writerows(accepted)
    if rejected:
        with open(args.rejected, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rejected[0].keys()))
            w.writeheader()
            w.writerows(rejected)

    print(f"\naccepted {len(accepted)} / rejected {len(rejected)}")
    print(f"  {rel(args.out)}")
    if rejected:
        print(f"  {rel(args.rejected)}")

    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
