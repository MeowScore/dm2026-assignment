from __future__ import annotations

import shutil
import sys
import zipfile
from pathlib import Path


def fixed_name(info: zipfile.ZipInfo) -> str:
    name = info.filename
    if not (info.flag_bits & 0x800):
        try:
            name = name.encode("cp437").decode("gbk")
        except UnicodeError:
            pass
    return name


def extract_safely(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(archive) as zf:
        print(f"{archive.name}: {len(zf.infolist())} entries", flush=True)
        for info in zf.infolist():
            name = fixed_name(info)
            target = (destination / name).resolve()
            if target != root and root not in target.parents:
                raise ValueError(f"Unsafe archive member: {name!r}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
            print(f"  extracted {name} ({info.file_size:,} bytes)", flush=True)


if __name__ == "__main__":
    archive = Path(sys.argv[1])
    destination = Path(sys.argv[2])
    extract_safely(archive, destination)
