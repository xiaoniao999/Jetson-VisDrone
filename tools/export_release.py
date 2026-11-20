#!/usr/bin/env python3
"""Export the current source tree, including uncommitted work, as a clean ZIP.

Usage: python3 tools/export_release.py --output /absolute/Jetson-VisDrone.zip
Only the documented source/document directories and root files are eligible.
Git ignore rules are honored when Git is available; an extracted copy uses a
conservative .gitignore fallback (negation cannot re-include excluded files).
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import zipfile


ROOT_FILES = {
    "README.md", "THIRD_PARTY.md", "CMakeLists.txt", "requirements-host.txt",
    ".gitignore", ".gitattributes",
}
SOURCE_DIRS = {"src", "include", "runtime", "tools", "tests", "plugins", "docs"}
SUFFIXES = {
    ".c", ".cc", ".cpp", ".h", ".hpp", ".cu", ".cuh", ".py", ".sh",
    ".json", ".md", ".txt", ".csv", ".tsv", ".svg", ".html", ".css",
    ".js", ".patch", ".cmake", ".toml", ".yaml", ".yml",
}
EXCLUDED_DIRS = {
    "outputs", "models", "runs", "venv", "__pycache__", "node_modules",
    "datasets", "raw", "raw_outputs", "calibration", "weights",
}
MAX_BYTES = 50 * 1024 * 1024
PREFIX = "Jetson-VisDrone/"


def excluded_directory(name: str) -> bool:
    return (name.startswith(".") or name in EXCLUDED_DIRS
            or name.startswith("build") or name.startswith("cmake-build"))


def eligible_file(relative: Path) -> bool:
    if len(relative.parts) == 1:
        return relative.name in ROOT_FILES
    if relative.parts[0] not in SOURCE_DIRS:
        return False
    if any(excluded_directory(part) for part in relative.parts[:-1]):
        return False
    if relative.name.startswith("."):
        return False
    # PNGs are publication figures only; video, photos, model binaries, rendered
    # DOCX/PDF working files and compiler outputs are outside this allowlist.
    return (relative.suffix.lower() in SUFFIXES
            or relative.name == "CMakeLists.txt"
            or (relative.parts[0] == "docs" and relative.suffix.lower() == ".png"))


def glob_regex(pattern: str) -> re.Pattern[str]:
    """Translate slash-aware Git wildcards for the conservative fallback."""
    pieces = pattern.split("/")
    result = ""
    for index, piece in enumerate(pieces):
        if piece == "**":
            result += ".*" if index == len(pieces) - 1 else "(?:[^/]+/)*"
            continue
        translated = fnmatch.translate(piece)
        # fnmatch's wrapper is (?s:... )\\Z; applying it per component keeps
        # ordinary '*' from crossing a directory separator.
        result += translated[4:-3].replace(".*", "[^/]*")
        if index != len(pieces) - 1:
            result += "/"
    return re.compile("^(?:" + result + ")$")


def fallback_ignored(root: Path, paths: list[Path]) -> set[str]:
    """Exclude positive .gitignore matches; never guess at re-inclusions.

    This intentionally errs toward exporting fewer files without Git. It
    handles root/nested rules, slash anchors, directory patterns and wildcards.
    """
    rules = []
    parents = {root}
    for relative in paths:
        parents.update((root / relative).parents)
    for parent in sorted(parents):
        if parent != root and root not in parent.parents:
            continue
        ignore = parent / ".gitignore"
        if not ignore.is_file() or ignore.is_symlink():
            continue
        for line in ignore.read_text(encoding="utf-8").splitlines():
            pattern = line.rstrip()
            if not pattern or pattern.startswith(("#", "!")):
                continue
            if pattern.startswith((r"\#", r"\!")):
                pattern = pattern[1:]
            directory_only = pattern.endswith("/")
            pattern = pattern.rstrip("/")
            anchored = pattern.startswith("/") or "/" in pattern
            pattern = pattern.lstrip("/")
            if pattern:
                rules.append((parent, directory_only, anchored, glob_regex(pattern)))
    ignored = set()
    for relative in paths:
        full_path = root / relative
        for parent, directory_only, anchored, regex in rules:
            if parent not in full_path.parents:
                continue
            parts = full_path.relative_to(parent).parts
            for count in range(1, len(parts) + 1):
                if directory_only and count == len(parts):
                    continue
                candidate = "/".join(parts[:count]) if anchored else parts[count - 1]
                if regex.fullmatch(candidate):
                    ignored.add(relative.as_posix())
                    break
            if relative.as_posix() in ignored:
                break
    return ignored


def ignored_files(root: Path, paths: list[Path]) -> tuple[set[str], str]:
    payload = b"".join(os.fsencode(path.as_posix()) + b"\0" for path in paths)
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "check-ignore", "--no-index", "-z", "--stdin"],
            input=payload, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
        )
    except OSError:
        result = None
    if result is not None and result.returncode in (0, 1):
        return ({os.fsdecode(part) for part in result.stdout.split(b"\0") if part},
                "git check-ignore --no-index")
    return fallback_ignored(root, paths), "conservative .gitignore fallback (no re-inclusions)"


def source_files(root: Path) -> tuple[list[Path], str]:
    candidates = []
    for directory, subdirs, names in os.walk(root, followlinks=False):
        parent = Path(directory)
        subdirs[:] = sorted(
            name for name in subdirs
            if not excluded_directory(name) and not (parent / name).is_symlink()
            and (parent != root or name in SOURCE_DIRS)
        )
        for name in sorted(names):
            path = parent / name
            relative = path.relative_to(root)
            if eligible_file(relative) and stat.S_ISREG(path.lstat().st_mode):
                candidates.append(relative)
    ignored, method = ignored_files(root, candidates)
    selected = sorted(path for path in candidates if path.as_posix() not in ignored)
    for path in selected:
        if (root / path).stat().st_size > MAX_BYTES:
            raise ValueError(f"File exceeds 50 MiB: {path.as_posix()}")
    if not selected:
        raise ValueError("No eligible files found")
    return selected, method


def export(root: Path, output: Path) -> dict:
    if not output.is_absolute():
        raise ValueError("--output must be an absolute path")
    if output.suffix.lower() != ".zip":
        raise ValueError("--output must end in .zip")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    if not output.parent.is_dir():
        raise ValueError(f"Output parent directory does not exist: {output.parent}")
    selected, method = source_files(root)
    entries = []
    created = False
    try:
        # Exclusive creation protects an existing archive even if another
        # process creates it after the checks above.
        with output.open("xb") as destination:
            created = True
            with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED,
                                 compresslevel=9) as archive:
                for relative in selected:
                    path = root / relative
                    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
                    with os.fdopen(descriptor, "rb") as source:
                        before = os.fstat(source.fileno())
                        if not stat.S_ISREG(before.st_mode) or before.st_size > MAX_BYTES:
                            raise ValueError(f"Ineligible or oversized file: {relative}")
                        info = zipfile.ZipInfo(PREFIX + relative.as_posix(), (1980, 1, 1, 0, 0, 0))
                        info.compress_type = zipfile.ZIP_DEFLATED
                        info.create_system = 3
                        info.external_attr = (stat.S_IFREG | (before.st_mode & 0o777)) << 16
                        digest = hashlib.sha256()
                        size = 0
                        with archive.open(info, "w") as target:
                            while chunk := source.read(1024 * 1024):
                                size += len(chunk)
                                if size > MAX_BYTES:
                                    raise ValueError(f"File grew beyond 50 MiB: {relative}")
                                digest.update(chunk)
                                target.write(chunk)
                        after = os.fstat(source.fileno())
                        if (size != before.st_size or before.st_mtime_ns != after.st_mtime_ns
                                or before.st_size != after.st_size):
                            raise ValueError(f"File changed during export: {relative}")
                    entries.append({"path": relative.as_posix(), "bytes": size,
                                    "sha256": digest.hexdigest()})
                manifest = {
                    "format_version": 1, "project": "Jetson-VisDrone",
                    "source": "current filesystem; includes eligible uncommitted files",
                    "ignore_method": method, "file_count": len(entries),
                    "total_bytes": sum(entry["bytes"] for entry in entries),
                    "manifest_note": "Paths are relative to Jetson-VisDrone/. This manifest excludes itself.",
                    "files": entries,
                }
                info = zipfile.ZipInfo(PREFIX + "RELEASE_MANIFEST.json", (1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.create_system = 3
                info.external_attr = (stat.S_IFREG | 0o644) << 16
                archive.writestr(info, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    except BaseException:
        if created:
            output.unlink(missing_ok=True)
        raise
    return {
        "output": str(output), "file_count": len(entries),
        "source_bytes": sum(entry["bytes"] for entry in entries),
        "zip_bytes": output.stat().st_size, "ignore_method": method,
        "largest_files": sorted(entries, key=lambda entry: entry["bytes"], reverse=True)[:10],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New absolute .zip path; never overwritten")
    args = parser.parse_args()
    try:
        result = export(Path(__file__).resolve().parents[1], args.output)
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        print(f"Export failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
