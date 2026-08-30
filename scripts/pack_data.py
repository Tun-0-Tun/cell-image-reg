#!/usr/bin/env python
"""Pack the raw inputs into one archive to carry to the server.

The repository holds no data.  This makes a single file out of what the
experiment plan needs: the four mask stacks, the four intensity stacks, the
twelve landmark files and the perturbed mask stacks -- about 33 MB, or 25 MB
compressed.  Trained checkpoints are left out because the plan retrains from
scratch; pass ``--with-checkpoints`` if you want them anyway (+220 MB).

    uv run python scripts/pack_data.py
    scp cellreg-data.tar.gz server:~/cellreg/
    # on the server
    tar xzf cellreg-data.tar.gz && uv run cellreg check-data

A ``MANIFEST.sha256`` travels inside the archive, so the transfer can be
verified rather than assumed.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cellreg import paths  # noqa: E402


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def collect(with_checkpoints: bool) -> list[Path]:
    if not paths.RAW.is_dir():
        raise SystemExit(f"no raw data at {paths.RAW}; run scripts/import_legacy_data.py first")

    wanted: list[Path] = []
    for sub in ("sequences", "perturbed", "legacy"):
        directory = paths.RAW / sub
        if directory.is_dir():
            wanted += sorted(p for p in directory.rglob("*") if p.is_file())
    if with_checkpoints:
        checkpoints = paths.RAW / "checkpoints"
        if checkpoints.is_dir():
            wanted += sorted(checkpoints.glob("*.pth"))
    return wanted


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--with-checkpoints", action="store_true", help="include the legacy weights")
    ap.add_argument("--out", type=Path, default=Path("cellreg-data.tar.gz"))
    args = ap.parse_args()

    files = collect(args.with_checkpoints)
    if not files:
        raise SystemExit("nothing to pack")

    lines = []
    total = 0
    for path in files:
        arcname = Path("data/raw") / path.relative_to(paths.RAW)
        lines.append(f"{sha256(path)}  {arcname}")
        total += path.stat().st_size
    manifest = "\n".join(lines) + "\n"

    with tarfile.open(args.out, "w:gz") as tar:
        for path in files:
            tar.add(path, arcname=str(Path("data/raw") / path.relative_to(paths.RAW)))
        info = tarfile.TarInfo("data/raw/MANIFEST.sha256")
        info.size = len(manifest.encode())
        tar.addfile(info, __import__("io").BytesIO(manifest.encode()))

    print(f"{len(files)} files, {total / 1e6:.1f} MB uncompressed")
    print(f"archive: {args.out}  ({args.out.stat().st_size / 1e6:.1f} MB)")
    print("\non the server:")
    print(f"  scp {args.out} <server>:~/cellreg/")
    print("  cd ~/cellreg && tar xzf", args.out.name)
    print("  uv run cellreg check-data")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
