"""Download and extract the MVTec AD hazelnut subset used in this project."""

import os
import zipfile

import requests
from tqdm import tqdm


def download_and_unzip(cf) -> None:
    """Download the dataset zip into ``cf.data_dir`` and extract it.

    Does nothing if ``cf.dataset_dir`` already exists.

    Args:
        cf: Experiment config (provides ``dataset_url``, ``data_dir`` and ``dataset_dir``).
    """
    if os.path.exists(cf.dataset_dir):
        print(f"Dataset already exists: {cf.dataset_dir}")
        return

    os.makedirs(cf.data_dir, exist_ok=True)
    zip_path = os.path.join(cf.data_dir, "temp_download.zip")

    # Seafile answers with a redirect to the actual file
    print(f"Downloading dataset from {cf.dataset_url}")
    with requests.get(
        cf.dataset_url, allow_redirects=True, stream=True, timeout=60
    ) as response:
        response.raise_for_status()
        with open(zip_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
    print(f"Downloaded: {os.path.getsize(zip_path) / 1024**2:.2f} MB")

    # extract, skipping macOS metadata and hidden files
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = [
            m for m in zf.namelist() if "__MACOSX/" not in m and not m.startswith(".")
        ]
        for member in tqdm(members, desc="Extracting"):
            zf.extract(member, cf.data_dir)

    os.remove(zip_path)
    print(f"Dataset ready: {cf.dataset_dir}")
