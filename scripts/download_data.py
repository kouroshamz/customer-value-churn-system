"""Download the CC BY 4.0 UCI Online Retail II workbook."""

from __future__ import annotations

import argparse
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import yaml


def download(config_path: str = "configs/base.yaml", force: bool = False) -> Path:
    """Download, verify as a ZIP, extract, and atomically place the workbook."""
    config_file = Path(config_path).resolve()
    config = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    root = config_file.parent.parent
    target = root / config["data"]["raw_path"]
    if target.exists() and not force:
        print(f"Already present: {target}")
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="online-retail-") as directory:
        archive = Path(directory) / "dataset.zip"
        print(f"Downloading {config['data']['dataset_url']}")
        urllib.request.urlretrieve(config["data"]["dataset_url"], archive)
        if not zipfile.is_zipfile(archive):
            raise RuntimeError("Downloaded payload is not a valid ZIP archive")
        with zipfile.ZipFile(archive) as bundle:
            members = [
                name for name in bundle.namelist() if name.lower().endswith((".xlsx", ".xls"))
            ]
            if len(members) != 1:
                raise RuntimeError(f"Expected one workbook, found: {members}")
            extracted = Path(bundle.extract(members[0], directory))
            shutil.move(str(extracted), target)
    print(f"Saved {target} ({target.stat().st_size / 1_000_000:.1f} MB)")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    download(args.config, args.force)
