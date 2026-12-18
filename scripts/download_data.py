#!/usr/bin/env python3
"""Download and verify raw data declared in data_sources.json.

The script intentionally uses only the Python standard library for URL,
checksum, and archive handling. Optional sources that are exposed through a
library-specific downloader, such as GEARS, are isolated behind their own source
type so the core data downloads remain lightweight.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import ssl
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = PROJECT_ROOT / "data_sources.json"
USER_AGENT = "ping-data-downloader/0.13"

# Set once in main() based on --no-verify-ssl and certifi availability.
_SSL_CONTEXT: ssl.SSLContext | None = None


def _make_ssl_context(no_verify: bool) -> ssl.SSLContext | None:
    if no_verify:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        print("[ssl] certificate verification disabled (--no-verify-ssl)", file=sys.stderr)
        return ctx
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download or verify raw datasets used by the PING analyses."
    )
    parser.add_argument(
        "--manifest",
        default=str(DEFAULT_MANIFEST),
        help="Path to the JSON data-source manifest.",
    )
    parser.add_argument(
        "--data-root",
        default=None,
        help="Directory for data-root targets. Defaults to the manifest default.",
    )
    parser.add_argument(
        "--no-verify-ssl",
        action="store_true",
        help=(
            "Disable SSL certificate verification. Use on servers where the CA bundle "
            "is missing or outdated. Installs certifi to fix this properly instead."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser("list", help="List datasets selected by name or group.")
    list_parser.add_argument("selectors", nargs="*", default=["all"])

    download_parser = subparsers.add_parser("download", help="Download datasets selected by name or group.")
    download_parser.add_argument("selectors", nargs="*", default=["all"])
    download_parser.add_argument("--force", action="store_true", help="Redownload even when targets exist.")
    download_parser.add_argument("--dry-run", action="store_true", help="Print actions without downloading.")

    verify_parser = subparsers.add_parser("verify", help="Verify checksums/expected targets.")
    verify_parser.add_argument("selectors", nargs="*", default=["all"])

    return parser.parse_args()


def load_manifest(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    names = [entry["name"] for entry in manifest.get("datasets", [])]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"duplicate dataset names in {path}: {duplicates}")
    return manifest


def data_root_from_args(args: argparse.Namespace, manifest: dict[str, Any]) -> Path:
    if args.data_root:
        root = Path(args.data_root)
    else:
        root = PROJECT_ROOT / manifest.get("default_data_root", "data")
    return root.expanduser().resolve()


def select_entries(manifest: dict[str, Any], selectors: list[str]) -> list[dict[str, Any]]:
    datasets = manifest.get("datasets", [])
    if not selectors or selectors == ["all"] or "all" in selectors:
        return list(datasets)

    by_name = {entry["name"]: entry for entry in datasets}
    selected: list[dict[str, Any]] = []
    unknown: list[str] = []
    for selector in selectors:
        if selector in by_name:
            selected.append(by_name[selector])
            continue
        matches = [entry for entry in datasets if selector in entry.get("groups", [])]
        if matches:
            selected.extend(matches)
        else:
            unknown.append(selector)
    if unknown:
        known_groups = sorted({group for entry in datasets for group in entry.get("groups", [])})
        raise ValueError(
            "unknown dataset or group "
            + ", ".join(repr(item) for item in unknown)
            + f"; known groups: {', '.join(known_groups)}"
        )

    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in selected:
        if entry["name"] not in seen:
            seen.add(entry["name"])
            deduped.append(entry)
    return deduped


def target_path(entry: dict[str, Any], data_root: Path) -> Path:
    target = Path(entry["target"]).expanduser()
    if target.is_absolute():
        return target
    return (data_root / target).resolve()


def all_targets(entry: dict[str, Any], data_root: Path) -> list[Path]:
    paths = [target_path(entry, data_root)]
    for extra in entry.get("extra_targets", []):
        extra_path = Path(extra).expanduser()
        if extra_path.is_absolute():
            paths.append(extra_path)
        else:
            paths.append((data_root / extra_path).resolve())
    return paths


def file_md5(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def target_is_valid(entry: dict[str, Any], data_root: Path) -> bool:
    paths = all_targets(entry, data_root)
    if not all(path.exists() for path in paths):
        return False
    expected = entry.get("md5")
    if expected and paths[0].is_file():
        return file_md5(paths[0]) == expected
    return True


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def stream_download(url: str, output: Path, force: bool = False) -> None:
    ensure_parent(output)
    part = output.with_suffix(output.suffix + ".part")
    if force and part.exists():
        part.unlink()

    offset = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": USER_AGENT}
    mode = "ab"
    if offset > 0:
        headers["Range"] = f"bytes={offset}-"
    else:
        mode = "wb"

    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, context=_SSL_CONTEXT) as response, part.open(mode) as handle:
            if offset > 0 and response.status == 200:
                handle.seek(0)
                handle.truncate()
            shutil.copyfileobj(response, handle, length=1024 * 1024)
    except urllib.error.HTTPError as exc:
        if offset > 0 and exc.code == 416:
            pass
        else:
            raise
    part.replace(output)


def download_first_url(urls: list[str], output: Path, force: bool) -> str:
    errors = []
    for url in urls:
        try:
            stream_download(url, output, force=force)
            return url
        except Exception as exc:  # noqa: BLE001 - preserve all failed alternatives.
            errors.append(f"{url}: {exc}")
            if output.exists():
                output.unlink()
            part = output.with_suffix(output.suffix + ".part")
            if part.exists():
                part.unlink()
    raise RuntimeError("all URL attempts failed:\n" + "\n".join(errors))


def extract_zip_member(zip_path: Path, member_hint: str, output: Path) -> None:
    ensure_parent(output)
    with zipfile.ZipFile(zip_path) as archive:
        members = archive.namelist()
        exact = [name for name in members if name == member_hint]
        suffix = [name for name in members if name.endswith("/" + member_hint) or name.endswith(member_hint)]
        matches = exact or suffix
        if not matches:
            raise FileNotFoundError(f"{member_hint!r} not found in {zip_path}; members: {members[:20]}")
        with archive.open(matches[0]) as source, output.open("wb") as dest:
            shutil.copyfileobj(source, dest)


def download_url_entry(entry: dict[str, Any], data_root: Path, force: bool) -> None:
    output = target_path(entry, data_root)
    url = entry["url"]
    print(f"[download] {entry['name']} -> {output}")
    stream_download(url, output, force=force)


def download_url_zip_entry(entry: dict[str, Any], data_root: Path, force: bool) -> None:
    output = target_path(entry, data_root)
    urls = entry.get("urls") or [entry["url"]]
    with tempfile.TemporaryDirectory(prefix="ping-download-") as tmp:
        zip_path = Path(tmp) / "source.zip"
        used_url = download_first_url(list(urls), zip_path, force=True)
        print(f"[extract] {entry['name']} from {used_url} -> {output}")
        extract_zip_member(zip_path, entry["extract_member"], output)


def download_gears_entry(entry: dict[str, Any], data_root: Path, force: bool) -> None:
    if target_is_valid(entry, data_root) and not force:
        print(f"[skip] {entry['name']} already exists")
        return
    try:
        from gears import PertData
    except ImportError as exc:
        raise RuntimeError(
            "GEARS is required for this download. Install GEARS, then rerun "
            "`python3 download_data.py download gears_gene2go`."
        ) from exc

    base_dir = target_path(entry, data_root).parent
    base_dir.mkdir(parents=True, exist_ok=True)
    print(f"[gears] downloading gene2go_all.pkl into {base_dir}")
    PertData(str(base_dir))  # the constructor fetches gene2go_all.pkl; no expression release is needed


DOWNLOADERS = {
    "url": download_url_entry,
    "url_zip": download_url_zip_entry,
    "gears": download_gears_entry,
}


def verify_entry(entry: dict[str, Any], data_root: Path) -> str:
    paths = all_targets(entry, data_root)
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        return "MISSING " + "; ".join(missing)
    expected = entry.get("md5")
    if expected and paths[0].is_file():
        observed = file_md5(paths[0])
        if observed != expected:
            return f"BAD_MD5 expected={expected} observed={observed}"
    return "OK"


def print_entries(entries: list[dict[str, Any]], data_root: Path) -> None:
    for entry in entries:
        groups = ",".join(entry.get("groups", []))
        print(
            f"{entry['name']}\t{entry['source_type']}\t{groups}\t"
            f"{target_path(entry, data_root)}\t{entry.get('description', '')}"
        )


def main() -> None:
    global _SSL_CONTEXT
    args = parse_args()
    _SSL_CONTEXT = _make_ssl_context(args.no_verify_ssl)
    manifest = load_manifest(Path(args.manifest))
    data_root = data_root_from_args(args, manifest)
    entries = select_entries(manifest, getattr(args, "selectors", ["all"]))

    if args.command == "list":
        print_entries(entries, data_root)
        return

    if args.command == "verify":
        failed = False
        for entry in entries:
            status = verify_entry(entry, data_root)
            print(f"{entry['name']}\t{status}")
            failed = failed or status != "OK"
        raise SystemExit(1 if failed else 0)

    if args.command == "download":
        for entry in entries:
            if target_is_valid(entry, data_root) and not args.force:
                print(f"[skip] {entry['name']} already verified")
                continue
            if args.dry_run:
                print(f"[dry-run] would download {entry['name']} -> {target_path(entry, data_root)}")
                continue
            started = time.time()
            source_type = entry["source_type"]
            if source_type not in DOWNLOADERS:
                raise ValueError(f"unsupported source_type for {entry['name']}: {source_type}")
            DOWNLOADERS[source_type](entry, data_root, args.force)
            status = verify_entry(entry, data_root)
            elapsed = time.time() - started
            print(f"[verify] {entry['name']}: {status} ({elapsed:.1f}s)")
            if status != "OK":
                raise SystemExit(1)
        return

    raise ValueError(f"unknown command: {args.command}")


if __name__ == "__main__":
    main()
