"""The run-directory naming convention. Imported by 06, 08, 09, 10 and 11.

    <PDB>-<arm>-s<seed>/ ... <arm>_model_<k>.cif

The seed is in the directory name because Boltz names output from the INPUT
filename: all five seeds of one arm would otherwise write <arm>_model_0.cif
to the same path, and the last job to finish would win silently.

The -s<seed> suffix is required; parse() returns None otherwise. That None is
also how every caller skips the _native/ and _dockq/ helper directories, so
the check lives here rather than in five scripts.

Stdlib only: 06 runs on the cluster before the analysis environment exists.
"""

ARMS = ("chain", "ligand")


def parse(name):
    """'7ZPY-chain-s0' -> ('7ZPY', 'chain', '0'); anything else -> None."""
    parts = name.split("-")
    if len(parts) < 3 or parts[-2] not in ARMS:
        return None
    seed = parts[-1]
    if seed[:1] != "s" or not seed[1:].isdigit():
        return None
    pdb = "-".join(parts[:-2])
    # Check the JOINED id, not the list: for "-chain-s0" the list is [""],
    # which is truthy, so a list check lets an empty PDB id through.
    if not pdb:
        return None
    return pdb, parts[-2], seed[1:]


def dirname(pdb_id, arm, seed):
    """Inverse of parse(), so no caller builds the string by hand."""
    return "%s-%s-s%s" % (pdb_id, arm, seed)
