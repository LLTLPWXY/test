import argparse
import glob as glob_mod
import json
import os
import re
import shutil
import sys
import tempfile
import zipfile

SUBMISSION_FILES = [
    "task1_pred.jsonl",
    "task2_zh2en_pred.jsonl",
    "task2_en2zh_pred.jsonl",
    "task3_pred.jsonl",
]

TEST_LINE_COUNT = 782


def validate_file(filepath: str, expected_count: int | None = None) -> tuple[bool, int, str]:
    if not os.path.exists(filepath):
        return False, 0, "file not found"

    try:
        with open(filepath, "r", encoding="utf-8") as f:
            lines = [l.strip() for l in f if l.strip()]
    except Exception as e:
        return False, 0, f"read error: {e}"

    count = len(lines)
    errors = []

    if expected_count is not None and count != expected_count:
        errors.append(f"expected {expected_count} lines, got {count}")

    for i, line in enumerate(lines, 1):
        try:
            data = json.loads(line)
        except json.JSONDecodeError as e:
            errors.append(f"line {i}: invalid JSON: {e}")

    if errors:
        return False, count, "; ".join(errors[:5])

    return True, count, "ok"


def _detect_next_version(prefix: str, output_dir: str) -> int:
    pattern = re.compile(r"^(\d+)_" + re.escape(prefix) + r"\.zip$")
    existing = []
    for fname in os.listdir(output_dir):
        m = pattern.match(fname)
        if m:
            existing.append(int(m.group(1)))
    if existing:
        return max(existing) + 1
    return 0


def _increment_stored_version(prefix: str, version: int) -> None:
    """Persist latest version to .package_version file."""
    vers_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".pkg_version")
    vers_map = {}
    if os.path.exists(vers_file):
        with open(vers_file, "r") as f:
            for line in f:
                k, v = line.strip().split("=", 1)
                vers_map[k] = int(v)
    vers_map[prefix] = version
    with open(vers_file, "w") as f:
        for k in sorted(vers_map.keys()):
            f.write(f"{k}={vers_map[k]}\n")


def main():
    parser = argparse.ArgumentParser(description="Package competition submission files into a zip archive")
    parser.add_argument("--run-dir", type=str, required=True,
                        help="Path to the directory containing pred files")
    parser.add_argument("--name-prefix", type=str, default="result",
                        help="Prefix for zip file name (default: result -> 0_result.zip)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output zip path (default: auto-detect version under <PWD>)")
    parser.add_argument("--no-validate", action="store_true",
                        help="Skip line count validation")

    args = parser.parse_args()

    run_dir = os.path.abspath(args.run_dir)
    if not os.path.isdir(run_dir):
        print(f"ERROR: run directory not found: {run_dir}")
        sys.exit(1)

    prefix = args.name_prefix.strip()
    if not prefix:
        print("ERROR: --name-prefix cannot be empty")
        sys.exit(1)

    if args.output:
        output_path = os.path.abspath(args.output)
    else:
        out_dir = os.getcwd()
        version = _detect_next_version(prefix, out_dir)
        output_path = os.path.join(out_dir, f"{version}_{prefix}.zip")

    if not output_path.endswith(".zip"):
        output_path += ".zip"

    found_files = []
    for fname in SUBMISSION_FILES:
        fpath = os.path.join(run_dir, fname)
        if os.path.exists(fpath):
            found_files.append((fname, fpath))

    if not found_files:
        print("ERROR: no submission files found in run directory")
        print(f"Expected: {', '.join(SUBMISSION_FILES)}")
        sys.exit(1)

    print(f"Run directory: {run_dir}")
    print(f"Found {len(found_files)}/{len(SUBMISSION_FILES)} submission files:")

    for fname, fpath in found_files:
        ok, count, msg = validate_file(fpath, None if args.no_validate else TEST_LINE_COUNT)
        status = f"OK ({count} lines)" if ok else f"WARN: {msg}"
        print(f"  {fname}: {status}")

    if not args.no_validate:
        bad = [(fname, fpath) for fname, fpath in found_files
               if not validate_file(fpath, TEST_LINE_COUNT)[0]]
        if bad:
            print(f"\nERROR: {len(bad)} file(s) failed validation. Use --no-validate to skip.")
            sys.exit(1)

    with tempfile.TemporaryDirectory() as tmpdir:
        for fname, fpath in found_files:
            dst = os.path.join(tmpdir, fname)
            shutil.copy2(fpath, dst)

        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)

        with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for fname, _ in found_files:
                src = os.path.join(tmpdir, fname)
                zf.write(src, fname)

    zip_size = os.path.getsize(output_path)
    print(f"\nPackage created: {output_path}")
    print(f"Size: {zip_size / 1024:.1f} KB")
    print(f"Files (bare names, no prefix):")
    with zipfile.ZipFile(output_path, "r") as zf:
        for name in zf.namelist():
            print(f"  {name}")
    print(f"Ready for upload to CodaBench.")

    version = int(re.search(r"(\d+)_", os.path.basename(output_path)).group(1))
    _increment_stored_version(prefix, version)


if __name__ == "__main__":
    main()
