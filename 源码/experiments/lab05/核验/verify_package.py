#!/usr/bin/env python3
"""Verify the portable report package against its saved SHA-256 manifest.

Python 3.9+, standard library only. No model, network, or source-data writes.
Regenerable outputs and legacy rendering caches are listed as exclusions.
"""
import argparse
import fnmatch
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import sys
from datetime import datetime, timezone
from urllib.parse import unquote, urlsplit


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def within(root, path):
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=Path("核验/package_verification.json"))
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output if args.output.is_absolute() else root / args.output
    output = output.resolve()
    manifest_path = root / "核验/package_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if manifest.get("schemaVersion") != 1 or manifest.get("hashAlgorithm") != "sha256":
        raise ValueError("Unsupported package manifest format")
    exclusions = manifest["exclusions"]

    def excluded(relative):
        parts = PurePosixPath(relative).parts
        return (relative in exclusions["paths"]
                or any(relative.startswith(prefix) for prefix in exclusions["prefixes"])
                or any(part in exclusions["directoryNames"] for part in parts)
                or any(fnmatch.fnmatchcase(relative, pattern) for pattern in exclusions["patterns"]))

    errors, expected = [], set()
    checked, total_bytes = 0, 0
    for entry in manifest["files"]:
        relative = entry["path"]
        canonical = PurePosixPath(relative)
        if (not relative or canonical.is_absolute() or ".." in canonical.parts
                or "\\" in relative or ":" in relative or canonical.as_posix() != relative):
            errors.append({"path": relative, "error": "invalid manifest path"})
            continue
        if relative in expected or excluded(relative):
            errors.append({"path": relative, "error": "duplicate or excluded manifest entry"})
            continue
        expected.add(relative)
        path = (root / relative).resolve()
        if not within(root, path) or not path.is_file():
            errors.append({"path": relative, "error": "missing or outside package"})
            continue
        size = path.stat().st_size
        actual_digest = digest(path)
        checked += 1
        total_bytes += size
        if size != entry["bytes"] or actual_digest != entry["sha256"]:
            errors.append({"path": relative, "error": "size or SHA-256 mismatch",
                           "actualBytes": size, "actualSha256": actual_digest})
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*")
              if p.is_file() and not excluded(p.relative_to(root).as_posix()) and p.resolve() != output}
    unlisted = sorted(actual - expected)
    if unlisted:
        errors.append({"error": "unlisted non-excluded files", "paths": unlisted})
    if len(expected) != manifest["fileCount"]:
        errors.append({"error": "manifest file count mismatch"})
    if sum(entry["bytes"] for entry in manifest["files"]) != manifest["totalBytes"]:
        errors.append({"error": "manifest byte count mismatch"})

    links, external_local_links = [], []
    link_pattern = re.compile(r'!?\[[^\]\n]*\]\((<[^>\n]+>|[^)\s]+)(?:\s+"[^"\n]*")?\)')
    for relative in manifest["linkDocuments"]:
        doc = root / relative
        if not doc.is_file():
            errors.append({"path": relative, "error": "missing link document"})
            continue
        text = doc.read_text(encoding="utf-8-sig")
        for match in link_pattern.finditer(text):
            target = match.group(1).strip("<>")
            if not target or target.startswith("#"):
                continue
            parsed = urlsplit(target)
            if parsed.scheme or parsed.netloc:
                continue
            path = (doc.parent / unquote(parsed.path)).resolve()
            item = {"document": relative, "line": text.count("\n", 0, match.start()) + 1,
                    "target": target}
            if not within(root, path):
                item["status"] = "companion_workspace_link_outside_package"
                external_local_links.append(item)
                continue
            item["status"] = "generated_receipt" if path == output else ("passed" if path.exists() else "missing")
            links.append(item)
            if item["status"] == "missing":
                errors.append({**item, "error": "broken package link"})

    receipt = {"status": "passed" if not errors else "failed", "schemaVersion": 1,
               "checkedAt": datetime.now(timezone.utc).isoformat(),
               "manifest": "核验/package_manifest.json", "manifestSha256": digest(manifest_path),
               "filesChecked": checked, "bytesChecked": total_bytes,
               "localLinksChecked": len(links), "links": links,
               "companionWorkspaceLinks": external_local_links,
               "errors": errors,
               "scope": "Verifies saved package bytes and package-local Markdown links; numerical and visual validation have separate receipts.",
               "modelCalls": 0, "networkCalls": 0}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: receipt[k] for k in ("status", "filesChecked", "bytesChecked", "localLinksChecked", "errors")},
                     ensure_ascii=False, indent=2))
    print("Receipt: " + str(output))
    return 0 if not errors else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print("Package verification failed: " + str(exc), file=sys.stderr)
        sys.exit(1)
