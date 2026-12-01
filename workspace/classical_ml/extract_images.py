#!/usr/bin/env python3
"""
extract_images.py
-----------------
Utility to find embedded base64 images in Markdown (.md) files,
decode them into image files in an 'assets/' directory,
and replace the massive base64 strings with clean relative image paths.

Usage:
    # Process a single markdown file:
    python extract_images.py 02_assumptions_failure_modes.md

    # Process all markdown files in the current folder:
    python extract_images.py --all

    # Dry-run (check without modifying):
    python extract_images.py --all --dry-run
"""

import argparse
import base64
import os
import re
import shutil
from pathlib import Path

# Common mime-type to file extension mapping
EXT_MAP = {
    "png": "png",
    "jpeg": "jpg",
    "jpg": "jpg",
    "svg+xml": "svg",
    "webp": "webp",
    "gif": "gif",
    "bmp": "bmp",
}

# Regex for Markdown image syntax: ![alt](data:image/<fmt>;base64,<data>)
MD_IMAGE_REGEX = re.compile(
    r"!\[(?P<alt>[^\]]*)\]\(data:image/(?P<fmt>[a-zA-Z0-9\+\-]+);base64,(?P<b64>[A-Za-z0-9+/=\s]+?)\)"
)

# Regex for HTML <img> tag: <img ... src="data:image/<fmt>;base64,<data>" ... />
HTML_IMAGE_REGEX = re.compile(
    r"""<img(?P<before>[^>]*?)src=["']data:image/(?P<fmt>[a-zA-Z0-9\+\-]+);base64,(?P<b64>[A-Za-z0-9+/=\s]+?)["'](?P<after>[^>]*?)>"""
)


def sanitize_filename(name: str) -> str:
    """Convert alt text or titles into safe filenames."""
    name = name.strip().lower()
    name = re.sub(r"[^\w\s-]", "", name)
    name = re.sub(r"[\s_-]+", "_", name)
    return name


def extract_images_from_file(
    md_file_path: str | Path,
    assets_dir_name: str = "assets",
    backup: bool = True,
    dry_run: bool = False,
) -> dict:
    """
    Extract base64 images from a markdown file, save them to assets/<doc_name>/,
    and update the markdown file with relative image links.

    Returns:
        dict with execution summary: count, total_bytes_saved, image_files
    """
    md_path = Path(md_file_path).resolve()
    if not md_path.exists() or not md_path.is_file():
        raise FileNotFoundError(f"Markdown file not found: {md_path}")

    with open(md_path, "r", encoding="utf-8") as f:
        content = f.read()

    original_size = len(content.encode("utf-8"))
    doc_stem = md_path.stem
    target_assets_dir = md_path.parent / assets_dir_name / doc_stem

    image_counter = 0
    extracted_images = []

    used_filenames = set()

    def get_unique_filename(base_name: str, ext: str) -> str:
        candidate = f"{base_name}.{ext}"
        counter = 1
        while candidate in used_filenames:
            candidate = f"{base_name}_{counter}.{ext}"
            counter += 1
        used_filenames.add(candidate)
        return candidate

    def replace_md_image(match: re.Match) -> str:
        nonlocal image_counter
        image_counter += 1
        alt_text = match.group("alt")
        fmt = match.group("fmt").lower()
        b64_data = match.group("b64")

        ext = EXT_MAP.get(fmt, fmt)
        slug = sanitize_filename(alt_text)
        base_name = slug if slug else f"image_{image_counter:02d}"
        filename = get_unique_filename(base_name, ext)

        # Clean whitespace from base64 string
        clean_b64 = re.sub(r"\s+", "", b64_data)
        image_bytes = base64.b64decode(clean_b64)

        image_file_path = target_assets_dir / filename
        extracted_images.append((image_file_path, image_bytes))

        # Relative path in POSIX format (forward slashes for markdown compatibility)
        rel_path = f"{assets_dir_name}/{doc_stem}/{filename}"
        return f"![{alt_text}]({rel_path})"

    def replace_html_image(match: re.Match) -> str:
        nonlocal image_counter
        image_counter += 1
        before = match.group("before")
        after = match.group("after")
        fmt = match.group("fmt").lower()
        b64_data = match.group("b64")

        ext = EXT_MAP.get(fmt, fmt)
        base_name = f"image_{image_counter:02d}"
        filename = get_unique_filename(base_name, ext)

        clean_b64 = re.sub(r"\s+", "", b64_data)
        image_bytes = base64.b64decode(clean_b64)

        image_file_path = target_assets_dir / filename
        extracted_images.append((image_file_path, image_bytes))

        rel_path = f"{assets_dir_name}/{doc_stem}/{filename}"
        return f'<img{before}src="{rel_path}"{after}>'

    # Run replacements
    new_content = MD_IMAGE_REGEX.sub(replace_md_image, content)
    new_content = HTML_IMAGE_REGEX.sub(replace_html_image, new_content)

    if image_counter == 0:
        return {
            "file": str(md_path.name),
            "images_extracted": 0,
            "bytes_saved": 0,
            "new_size_kb": original_size / 1024,
        }

    new_size = len(new_content.encode("utf-8"))
    bytes_saved = original_size - new_size

    if dry_run:
        return {
            "file": str(md_path.name),
            "images_extracted": image_counter,
            "bytes_saved": bytes_saved,
            "new_size_kb": new_size / 1024,
            "dry_run": True,
        }

    # Create assets folder and write decoded images
    target_assets_dir.mkdir(parents=True, exist_ok=True)
    for img_path, img_bytes in extracted_images:
        with open(img_path, "wb") as img_file:
            img_file.write(img_bytes)

    # Optional backup
    if backup:
        backup_path = md_path.with_suffix(md_path.suffix + ".bak")
        shutil.copy2(md_path, backup_path)

    # Overwrite markdown file with clean content
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(new_content)

    return {
        "file": str(md_path.name),
        "images_extracted": image_counter,
        "bytes_saved": bytes_saved,
        "new_size_kb": new_size / 1024,
        "assets_dir": str(target_assets_dir),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Extract base64 images from Markdown files to an assets folder."
    )
    parser.add_argument(
        "files",
        nargs="*",
        help="One or more markdown files to process (e.g. 02_assumptions_failure_modes.md)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Process all .md files in the current working directory",
    )
    parser.add_argument(
        "--assets-dir",
        default="assets",
        help="Directory name where extracted images should be stored (default: 'assets')",
    )
    parser.add_argument(
        "--no-backup",
        action="store_true",
        help="Do not create .bak backup files before modifying markdown files",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Scan and report images found without creating files or modifying markdown",
    )

    args = parser.parse_args()

    target_files = []
    if args.all:
        target_files = sorted(Path(".").glob("*.md"))
    elif args.files:
        target_files = [Path(p) for p in args.files]
    else:
        parser.print_help()
        return

    print("=" * 60)
    print("Base64 Markdown Image Extractor")
    print("=" * 60)

    for md_file in target_files:
        if not md_file.exists():
            print(f"[-] Skipping: {md_file} (not found)")
            continue

        res = extract_images_from_file(
            md_file,
            assets_dir_name=args.assets_dir,
            backup=not args.no_backup,
            dry_run=args.dry_run,
        )

        if res["images_extracted"] > 0:
            prefix = "[DRY-RUN] " if args.dry_run else "[OK] "
            print(
                f"{prefix}{res['file']}: {res['images_extracted']} images extracted | "
                f"Saved {res['bytes_saved'] / 1024:.1f} KB | New file size: {res['new_size_kb']:.1f} KB"
            )
        else:
            print(f"[i] {res['file']}: No base64 images found.")

    print("=" * 60)
    print("Done!")


if __name__ == "__main__":
    main()
