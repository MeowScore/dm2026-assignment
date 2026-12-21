"""Assemble the final course-submission ZIP (without bulk datasets/caches)."""
from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DELIV = ROOT / "deliverables"
TOP = "24371380_刘凯文_数据挖掘导论2026课程大作业"
ZIP_PATH = DELIV / f"{TOP}.zip"
STAGE = ROOT / ".cache/submission_staging" / TOP


def main():
    if STAGE.parent.exists():
        shutil.rmtree(STAGE.parent)
    STAGE.mkdir(parents=True)
    (STAGE / "deliverables").mkdir()
    shutil.copy2(DELIV / "数据挖掘导论2026课程大作业报告_24371380_刘凯文.pdf", STAGE / "deliverables/数据挖掘导论2026课程大作业报告_24371380_刘凯文.pdf")
    shutil.copy2(DELIV / "分工说明_24371380_刘凯文.pdf", STAGE / "deliverables/分工说明_24371380_刘凯文.pdf")
    shutil.copy2(ROOT / "README.md", STAGE / "README.md")
    shutil.copy2(ROOT / "requirements.txt", STAGE / "requirements.txt")
    (STAGE / "scripts").mkdir()
    for p in sorted((ROOT / "scripts").glob("*.py")):
        shutil.copy2(p, STAGE / "scripts" / p.name)
    (STAGE / "results").mkdir()
    for p in sorted((ROOT / "results").iterdir()):
        if p.is_file() and p.suffix.lower() in {".json", ".csv"}:
            shutil.copy2(p, STAGE / "results" / p.name)
    (STAGE / "figures").mkdir()
    for p in sorted((ROOT / "figures").glob("*.png")):
        shutil.copy2(p, STAGE / "figures" / p.name)
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for p in sorted(STAGE.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=f"{TOP}/{p.relative_to(STAGE).as_posix()}")
    print(f"created {ZIP_PATH} ({ZIP_PATH.stat().st_size/1024**2:.2f} MiB, {sum(1 for p in STAGE.rglob('*') if p.is_file())} files)")


if __name__ == "__main__":
    main()
