#!/usr/bin/env python3
"""complexes.csv -> one cached MSA per receptor, from the ColabFold MMseqs2 server.

WHERE IT SITS
    filter candidates      propedia csv  -> candidates.csv
    validate structures    mmCIF         -> complexes.csv
    generate SMILES        complexes.csv -> smiles.csv + atom_maps.json
    write inputs           both          -> runs/inputs/<pdb>/{chain,ligand}.yaml
 >> generate MSAs          complexes.csv -> data/raw/msa/<pdb>_A.a3m
    predict, then score    predictions   -> metrics

WHY THIS IS A SEPARATE STEP AND NOT `--use_msa_server`
    Boltz can generate an MSA inline while predicting. Doing that here would be
    a design error: it would run once per ARM, and the server can return
    different hits on different days. The two arms would then be built on
    different alignments, and the receptor -- the half of the complex that is
    supposed to be identical -- would differ between them. Since the receptor's
    MSA shapes its predicted structure far more strongly than the peptide's
    declaration does, that drift would swamp the effect being measured.

    So the alignment is fetched ONCE per receptor, written to a file, and both
    YAMLs point at that file by path. Already-cached files are never refetched;
    delete one deliberately if you want it regenerated, and expect the
    predictions built on it to need rerunning.

PROTOCOL
    Reimplements what Boltz's own client does (src/boltz/data/msa/mmseqs2.py,
    itself a copy of ColabFold's run_mmseqs2), so the files are byte-compatible
    with what `--use_msa_server` would have produced:
      POST {host}/ticket/msa      form-encoded q=<fasta>, mode=env
      GET  {host}/ticket/{id}     poll until status COMPLETE
      GET  {host}/result/download/{id}   -> tar.gz
    then concatenate uniref.a3m and bfd.mgnify30.metaeuk30.smag30.a3m from the
    archive, in that order, which is what mode "env" returns.

    This sends receptor sequences to a third-party server (api.colabfold.com).
    They are public PDB sequences, and the request carries nothing else.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_IN = ROOT / "data" / "curated" / "complexes.csv"
DEFAULT_MSA_DIR = ROOT / "data" / "raw" / "msa"

HOST = "https://api.colabfold.com"

# Chain ID the receptor is given in every YAML, so the filename matches the path
# the input writer emits.
RECEPTOR_ID = "A"

# mode "env" is what Boltz requests by default (use_env=True, use_filter=True).
# Changing it changes which databases are searched and therefore the alignment,
# so it is recorded in the sidecar next to every file.
DEFAULT_MODE = "env"

# The two archive members mode "env" produces, concatenated in this order.
A3M_MEMBERS = ("uniref.a3m", "bfd.mgnify30.metaeuk30.smag30.a3m")

# Generic UA: no personal or project identifying details.
UA = {"User-Agent": "peptide-benchmark-curation/0.1"}

POLL_STATES = ("UNKNOWN", "RUNNING", "PENDING")
MAX_ERRORS = 6          # consecutive network failures before giving up
MAX_POLLS = 240         # ~30-40 min at 5-10 s per poll, then treat as stuck


def rel(p: Path) -> str:
    """Path relative to the repo root for display, absolute if outside it."""
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def request(url: str, data: dict | None = None, timeout: int = 30) -> bytes:
    """One HTTP call, retried on transient network failure.

    Every call goes through here, submit, poll and download alike. An earlier
    version retried only the first two and let a dropped download raise, which
    threw away a finished server-side job over one bad connection -- seen once
    on the first run.
    """
    body = urllib.parse.urlencode(data).encode() if data else None
    errors = 0
    while True:
        try:
            req = urllib.request.Request(url, data=body, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            # An HTTP status is the server's answer, not a broken connection;
            # retrying a 4xx would just repeat it.
            if isinstance(exc, urllib.error.HTTPError) and exc.code < 500:
                raise
            errors += 1
            if errors > MAX_ERRORS:
                raise RuntimeError(f"{url} failed {errors} times: {exc}") from exc
            print(f"       network error ({type(exc).__name__}), retry "
                  f"{errors}/{MAX_ERRORS}", flush=True)
            time.sleep(5)


def request_json(url: str, data: dict | None = None) -> dict:
    """As request(), but parse JSON. A non-JSON body means the server is unwell,
    which the reference client also treats as an error rather than crashing."""
    try:
        return json.loads(request(url, data))
    except json.JSONDecodeError:
        return {"status": "ERROR"}


def pause() -> None:
    """Sleep 5-10 s, as the reference client does. The jitter keeps many clients
    from polling in lockstep; the server asks for nothing faster."""
    time.sleep(5 + random.randint(0, 5))


def fetch_msa(sequence: str, mode: str, verbose: bool = True) -> tuple[bytes, str]:
    """Submit one sequence, wait for it, and return (a3m bytes, ticket id).

    One sequence per ticket rather than batching all ten. Batching would be
    fewer requests, but a single failure would then cost every receptor, and
    nothing could be cached until the whole batch finished.
    """
    # --- submit, retrying while the server is rate-limiting ----------------
    # Header ">101" matches the reference client's numbering, which the a3m
    # assembly below keys on.
    query = f">101\n{sequence}\n"
    while True:
        out = request_json(f"{HOST}/ticket/msa", {"q": query, "mode": mode})
        status = out.get("status")
        if status in ("ERROR", "MAINTENANCE"):
            raise RuntimeError(f"server returned {status}: {out}")
        # RATELIMIT and UNKNOWN both mean "ask again later", not "failed".
        if status == "RATELIMIT":
            if verbose:
                print("       rate-limited, waiting", flush=True)
            pause()
            continue
        break

    ticket = out["id"]

    # --- poll --------------------------------------------------------------
    polls = 0
    while out.get("status") in POLL_STATES:
        polls += 1
        if polls > MAX_POLLS:
            raise RuntimeError(f"ticket {ticket} still {out.get('status')} after "
                               f"{polls} polls; giving up")
        pause()
        out = request_json(f"{HOST}/ticket/{ticket}")

    if out.get("status") != "COMPLETE":
        raise RuntimeError(f"ticket {ticket} ended as {out.get('status')}: {out}")

    # --- download and assemble ---------------------------------------------
    blob = request(f"{HOST}/result/download/{ticket}", timeout=300)
    return assemble_a3m(blob), ticket


def assemble_a3m(archive: bytes) -> bytes:
    """Pull the a3m members out of the result archive and concatenate them.

    Read straight from memory rather than extracting to disk: a tar from a
    remote server is untrusted input, and members are taken by exact name, so a
    path-traversal entry has nothing to act on.

    The server separates per-query blocks with NUL bytes, which are stripped --
    only one query was submitted, so everything belongs to header ">101".
    """
    parts: list[bytes] = []
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tf:
        names = set(tf.getnames())
        for member in A3M_MEMBERS:
            if member not in names:
                continue        # "all" mode returns uniref.a3m only
            handle = tf.extractfile(member)
            if handle is None:
                continue
            parts.append(handle.read().replace(b"\x00", b""))

    if not parts:
        raise RuntimeError(f"archive holds none of {A3M_MEMBERS}; got {sorted(names)}")
    return b"".join(parts)


def summarise(a3m: bytes) -> str:
    """Depth and width of an alignment, for the console line."""
    text = a3m.decode("utf-8", errors="replace")
    heads = [ln for ln in text.splitlines() if ln.startswith(">")]
    first = next((ln for ln in text.splitlines() if ln and not ln.startswith(">")), "")
    return f"{len(heads):>5} sequences, query {len(first)} columns"


def main() -> int:
    # --- STEP 1. arguments -------------------------------------------------
    ap = argparse.ArgumentParser()
    ap.add_argument("--complexes", type=Path, default=DEFAULT_IN)
    ap.add_argument("--msa-dir", type=Path, default=DEFAULT_MSA_DIR)
    ap.add_argument("--mode", default=DEFAULT_MODE,
                    help="MMseqs2 search mode; 'env' is what Boltz requests")
    ap.add_argument("--limit", type=int, default=0,
                    help="stop after N new alignments (0 = no limit)")
    # Nothing leaves the machine under --dry-run. Use it to see what would be
    # requested before touching the server.
    ap.add_argument("--dry-run", action="store_true",
                    help="list what is missing and exit without contacting the server")
    args = ap.parse_args()

    if not args.complexes.exists():
        sys.exit(f"missing {args.complexes} -- run scripts/02_validate_structures.py first")

    with open(args.complexes, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    # --- STEP 2. work out what is actually missing -------------------------
    # The cache is the point of this script, so the first thing it does is skip
    # everything already fetched. Deleting a file is the only way to refetch it.
    args.msa_dir.mkdir(parents=True, exist_ok=True)
    todo = []
    for r in rows:
        pdb_id = r["pdb_id"].upper()
        dest = args.msa_dir / f"{pdb_id}_{RECEPTOR_ID}.a3m"
        seq = r["observed_receptor_seq"].strip().upper()
        if dest.exists() and dest.stat().st_size > 0:
            print(f"  [skip] {pdb_id}  cached  ({summarise(dest.read_bytes())})")
            continue
        todo.append((pdb_id, seq, dest))

    if not todo:
        print(f"\nall {len(rows)} receptor alignments already cached in "
              f"{rel(args.msa_dir)}")
        return 0

    print(f"\n{len(todo)} of {len(rows)} receptors need an alignment:")
    for pdb_id, seq, _ in todo:
        print(f"    {pdb_id}  {len(seq)} residues")

    if args.dry_run:
        print(f"\ndry run: nothing sent. Drop --dry-run to fetch from {HOST}")
        return 0

    # --- STEP 3. fetch, one receptor at a time -----------------------------
    print(f"\nfetching from {HOST} (mode {args.mode}); "
          f"a few minutes per receptor is normal\n")

    n_done, n_failed = 0, 0
    for pdb_id, seq, dest in todo:
        if args.limit and n_done >= args.limit:
            print(f"  stopping at --limit {args.limit}")
            break
        print(f"  [..] {pdb_id}  {len(seq)} residues", flush=True)
        started = time.time()
        try:
            a3m, ticket = fetch_msa(seq, args.mode)
        except (RuntimeError, urllib.error.URLError, OSError, tarfile.TarError) as exc:
            n_failed += 1
            print(f"  [--] {pdb_id}  {type(exc).__name__}: {exc}")
            continue

        # Written only after a complete download, so an interrupted fetch cannot
        # leave a truncated file that the cache check above would trust.
        dest.write_bytes(a3m)
        # Sidecar: which ticket, which mode, when. The alignment is not
        # reproducible on demand -- the server's databases move -- so this is
        # the only provenance there will ever be for it.
        dest.with_suffix(".json").write_text(json.dumps({
            "pdb_id": pdb_id,
            "chain": RECEPTOR_ID,
            "query_len": len(seq),
            "mode": args.mode,
            "host": HOST,
            "ticket": ticket,
            "fetched_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "bytes": len(a3m),
        }, indent=1), encoding="utf-8")

        n_done += 1
        print(f"  [OK] {pdb_id}  {summarise(a3m)}  "
              f"({time.time() - started:.0f}s)")

    # --- STEP 4. report ----------------------------------------------------
    print(f"\nfetched {n_done}, failed {n_failed}")
    print(f"  {rel(args.msa_dir)}")
    if n_failed:
        print("  re-run to retry the failures; cached files are left alone")
    else:
        print("  next: python scripts/04_write_inputs.py --require-msa")

    return 1 if n_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
