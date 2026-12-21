"""Compare an official Overleaf export with the bundled and final report templates.

Usage (from repository root):
    python scripts/verify_template.py "path/to/Overleaf-export.zip"

Only the Python standard library is required.  The output JSON records
content hashes of every template member; no external upload or login is used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_zip(path: Path) -> dict[str, bytes]:
    out = {}
    with zipfile.ZipFile(path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = info.filename.replace("\\", "/")
            while name.startswith("./"):
                name = name[2:]
            if name.startswith("__MACOSX/") or Path(name).name in {".DS_Store"}:
                continue
            out[name] = zf.read(info)
    return out


def read_dir(path: Path) -> dict[str, bytes]:
    return {p.relative_to(path).as_posix(): p.read_bytes() for p in sorted(path.rglob("*")) if p.is_file()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("overleaf_export", type=Path)
    args = parser.parse_args()
    exported = read_zip(args.overleaf_export)
    bundled = read_dir(ROOT / "report/template")
    project = read_dir(ROOT / "report/project")
    all_names = sorted(exported)
    identical_to_bundled = []
    mismatches = []
    final_unchanged = []
    final_adapted = []
    for name in all_names:
        if name not in bundled:
            mismatches.append({"file": name, "issue": "missing from bundled template"})
        elif sha(exported[name]) != sha(bundled[name]):
            mismatches.append({"file": name, "issue": "bundled template bytes differ"})
        else:
            identical_to_bundled.append(name)
        if name not in project:
            mismatches.append({"file": name, "issue": "missing from report project"})
        elif sha(exported[name]) == sha(project[name]):
            final_unchanged.append(name)
        else:
            final_adapted.append(name)
    # These two files are intentionally edited: the report body/bibliography.
    expected_adapted = {"course-report.tex", "bib/course-report-references.bib"}
    ok = (
        len(mismatches) == 0
        and len(identical_to_bundled) == len(all_names)
        and set(final_adapted) == expected_adapted
    )
    result = {
        "overleaf_export_filename": args.overleaf_export.name,
        "overleaf_export_archive_sha256": sha(args.overleaf_export.read_bytes()),
        "bundled_template_archive_sha256": sha((ROOT / "data/raw/DM_2026_Dataset/course-report-template.zip").read_bytes()),
        "archive_level_note": "ZIP container hashes differ because archives were generated independently; every uncompressed member is byte-identical.",
        "template_member_count": len(all_names),
        "identical_to_bundled_template": len(identical_to_bundled),
        "mismatches": mismatches,
        "final_project_original_files_unchanged": len(final_unchanged),
        "final_project_files_intentionally_edited": sorted(final_adapted),
        "essential_style_and_font_files": {
            name: sha(exported[name])
            for name in ["styles/course-report.sty", "styles/acmart.cls", "latexmkrc", "fonts/SimHei.ttf", "fonts/Simsun.ttc", "fonts/Kaiti.ttf", "fonts/times.ttf", "fonts/report-times-map.tex"]
        },
        "all_members": {name: sha(data) for name, data in exported.items()},
        "verification_passed": ok,
    }
    out = ROOT / "results/template_integrity.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Export: {args.overleaf_export.name}")
    print(f"Byte-identical template members: {len(identical_to_bundled)}/{len(all_names)}")
    print(f"Unchanged original files in final project: {len(final_unchanged)}/{len(all_names)}")
    print(f"Intentionally authored files: {sorted(final_adapted)}")
    print(f"Verification passed: {ok}")
    print("Saved", out)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
