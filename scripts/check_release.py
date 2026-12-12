#!/usr/bin/env python3
"""Release contract gate for Paper 1.

One command, non-zero exit on any deviation from the documented release state.
Checks the parts of the contract that nothing else asserts: paper page counts,
fonts, overfull boxes, undefined refs, the arXiv tarball packaging, and the
pytest count. Run from image-to-3d-benchmark/.

Usage: python3 scripts/check_release.py [--repo-root PATH] [--paper-dir PATH]
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tarfile
from pathlib import Path

EXPECT_PAGES = {"main": 8, "main_anonymous": 8, "main_6page": 6, "main_6page_anonymous": 6}
EXPECT_TYPE3 = 0
EXPECT_HBOX = 0
EXPECT_VBOX_8P = 1  # ponytail: the 8p builds each carry exactly 1 overfull vbox today
EXPECT_VBOX_6P = 0
EXPECT_PASSED = 1039  # floor: offline runs skip the network-only kernel-clone test
EXPECT_SKIPPED = (32, 33)  # online 32, offline 33 (tests/test_kernel_clone_source.py)
STAGED = Path("../kaggle_runs_v2/merged_400_v21/staged_v21")

results: list[tuple[bool, str, str]] = []


def run(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, cwd=str(cwd) if cwd else None)


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append((ok, name, detail))
    return ok


def pdf_info(pdf: Path) -> str:
    return subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout


def pdf_fonts(pdf: Path) -> str:
    return subprocess.run(["pdffonts", str(pdf)], capture_output=True, text=True).stdout


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", default=None, help="default: repo root above this script")
    ap.add_argument("--paper-dir", default=None, help="default: <workspace>/paper")
    a = ap.parse_args()
    # Anchor to this file so the gate runs from any cwd, not just the repo root.
    script_repo = Path(__file__).resolve().parent.parent
    repo = Path(a.repo_root).resolve() if a.repo_root else script_repo
    paper = Path(a.paper_dir).resolve() if a.paper_dir else (script_repo.parent / "paper")

    # --- paper builds -------------------------------------------------------
    for stem, pages in EXPECT_PAGES.items():
        pdf, log = paper / f"{stem}.pdf", paper / f"{stem}.log"
        if not pdf.exists():
            check(f"{stem}.pdf exists", False, str(pdf))
            continue
        check(f"{stem}.pdf exists", True)
        info = pdf_info(pdf)
        got = int(info.split("Pages:")[1].split()[0]) if "Pages:" in info else -1
        check(f"{stem} page count = {pages}", got == pages, f"got {got}")
        n3 = sum(1 for ln in pdf_fonts(pdf).splitlines() if "Type 3" in ln)
        check(f"{stem} Type-3 fonts = {EXPECT_TYPE3}", n3 == EXPECT_TYPE3, f"got {n3}")
        text = log.read_text(errors="replace") if log.exists() else ""
        hbox = len(re.findall(r"Overfull \\hbox", text))
        vbox = len(re.findall(r"Overfull \\vbox", text))
        want_v = EXPECT_VBOX_8P if pages == 8 else EXPECT_VBOX_6P
        check(f"{stem} overfull hbox = {EXPECT_HBOX}", hbox == EXPECT_HBOX, f"got {hbox}")
        check(f"{stem} overfull vbox = {want_v}", vbox == want_v, f"got {vbox}")
        check(
            f"{stem} no undefined references",
            "LaTeX Warning: Reference" not in text
            and "undefined" not in text.lower().replace("undefined control", ""),
        )

    # --- arXiv / conference tarball packaging (split 2026-12-12) -----------
    # Two archives, each carrying exactly ONE top-level .tex: arXiv gets
    # main.tex, the double-blind venue gets main_anonymous.tex. A top-level
    # main*.tex count other than 1 is the failure this gate exists to catch.
    for archive, expected_main in (
        ("arxiv_main.tar.gz", "main.tex"),
        ("submission_anonymous.tar.gz", "main_anonymous.tex"),
        ("submission_6page_anonymous.tar.gz", "main_6page_anonymous.tex"),
    ):
        tb = paper / archive
        if not tb.exists():
            check(f"{archive} exists", False, str(tb))
            continue
        check(f"{archive} exists", True)
        with tarfile.open(tb) as t:
            names = t.getnames()
        mains = [n for n in names if re.fullmatch(r"main(_6page)?(_anonymous)?\.tex", n)]
        check(f"{archive} ships exactly one main .tex", len(mains) == 1, f"found {mains}")
        check(f"{archive} main file is {expected_main}", mains == [expected_main], f"found {mains}")
        check(
            f"{archive} includes references.bib and figures",
            "references.bib" in names and len([n for n in names if n.startswith("figures/")]) == 2,
            str(names),
        )
        main_file = paper / expected_main
        if main_file.exists():
            tex = main_file.read_text(errors="replace")
            pinned = "3d6df8a" in tex and "6ee7431c" in tex
            check(
                f"{expected_main} pins both provenance SHAs",
                pinned,
                "expected 3d6df8a and 6ee7431c",
            )

    stale = paper / "arxiv_submission.tar.gz"
    if stale.exists():
        check(
            "superseded arxiv_submission.tar.gz removed",
            False,
            "still holds two top-level .tex files; delete it before upload",
        )

    # --- repo gates ---------------------------------------------------------
    r = run(
        ["python3", "scripts/validate_results.py", "results/unified_results_4engines_100obj.csv"],
        repo,
    )
    check("validate_results n=100 CSV", r.returncode == 0, (r.stdout + r.stderr).strip()[-160:])
    r = run(
        [
            "python3",
            "scripts/validate_results.py",
            "results/unified_results_4engines.csv",
            "--partial",
        ],
        repo,
    )
    check("validate_results n=10 CSV", r.returncode == 0, (r.stdout + r.stderr).strip()[-160:])
    r = run(
        [
            "python3",
            "scripts/build_mesh_manifest_v21.py",
            "--check-only",
            "--run-root",
            str(STAGED),
        ],
        repo,
    )
    check(
        "mesh manifest 400/400",
        "verified 400 meshes" in r.stdout,
        (r.stdout + r.stderr).strip()[-160:],
    )
    r = run(["ruff", "check", "src/", "tests/", "scripts/"], repo)
    check("ruff check", r.returncode == 0, r.stdout.strip()[-160:])
    r = run(["ruff", "format", "--check", "src/", "tests/", "scripts/"], repo)
    check("ruff format --check", r.returncode == 0, r.stdout.strip()[-160:])

    # --- test suite ---------------------------------------------------------
    r = run(["python3", "-m", "pytest", "tests/", "-q"], repo)
    tail = [
        ln
        for ln in r.stdout.strip().splitlines()
        if "passed" in ln or "failed" in ln or "error" in ln
    ]
    line = tail[-1] if tail else r.stdout.strip()[-200:]
    m = re.search(r"(\d+) passed", line)
    s = re.search(r"(\d+) skipped", line)
    f = re.search(r"(\d+) failed", line)
    check(
        f"pytest passed >= {EXPECT_PASSED}",
        m is not None and int(m.group(1)) >= EXPECT_PASSED,
        line,
    )
    check("pytest 0 failed", (not f or int(f.group(1)) == 0), line)
    check("pytest 0 errors", "error" not in line.lower(), line)
    check(
        f"pytest skipped in {EXPECT_SKIPPED} (online or offline)",
        s is not None and int(s.group(1)) in EXPECT_SKIPPED,
        f"got {int(s.group(1)) if s else 'none'}; offline adds one skip in "
        "tests/test_kernel_clone_source.py (no network access to the remote)",
    )

    failed = [x for x in results if not x[0]]
    for ok, name, detail in results:
        mark = "PASS" if ok else "FAIL"
        print(f"[{mark}] {name}" + (f"  -- {detail}" if not ok and detail else ""))
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed.")
    if failed:
        print(f"RED: {len(failed)} check(s) fail. Do not release until these are green.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
