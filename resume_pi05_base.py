"""Resume the OpenPI pi05_base/params download from its local cache."""

import base64
import os
from pathlib import Path

from filelock import FileLock
import google_crc32c
from google.api_core.exceptions import Forbidden, Unauthorized
from google.cloud import storage
from tqdm import tqdm


BUCKET = "openpi-assets"
PREFIX = "checkpoints/pi05_base/params/"
BLOCK_BYTES = 8 * 1024 * 1024


def matches_blob(path, blob):
    if not path.is_file() or path.stat().st_size != blob.size:
        return False
    checksum = google_crc32c.Checksum()
    with path.open("rb") as source:
        while block := source.read(BLOCK_BYTES):
            checksum.update(block)
    return base64.b64encode(checksum.digest()).decode("ascii") == blob.crc32c


def download_remaining(blob, path, offset):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab" if offset else "wb") as target, tqdm(
        total=blob.size, initial=offset, unit="B", unit_scale=True, unit_divisor=1024,
        desc=path.name, leave=False,
    ) as progress:
        while offset < blob.size:
            stop = min(offset + BLOCK_BYTES, blob.size)
            block = blob.download_as_bytes(
                start=offset,
                end=stop - 1,
                raw_download=True,
                if_generation_match=blob.generation,
                checksum=None,
                timeout=60,
            )
            if len(block) != stop - offset:
                raise OSError(f"Unexpected byte count from Cloud Storage for {blob.name}")
            target.write(block)
            offset = stop
            progress.update(len(block))


def recover_blob(blob, path):
    if matches_blob(path, blob):
        return
    size = path.stat().st_size if path.is_file() else 0
    offset = size if size < blob.size else 0
    if offset:
        print(f"Resuming {blob.name} at byte {offset:,}", flush=True)
    else:
        print(f"Downloading {blob.name}", flush=True)
    download_remaining(blob, path, offset)
    if matches_blob(path, blob):
        return
    if offset:
        print(f"Checksum mismatch for {blob.name}; retrying that file from byte 0", flush=True)
        download_remaining(blob, path, 0)
        if matches_blob(path, blob):
            return
    raise OSError(f"Checksum verification failed for {blob.name}")


def main():
    cache = Path(os.environ.get("OPENPI_DATA_HOME", "~/.cache/openpi")).expanduser()
    final = cache / BUCKET / PREFIX.rstrip("/")
    partial = final.with_suffix(".partial")
    final.parent.mkdir(parents=True, exist_ok=True)

    with FileLock(final.with_suffix(".lock"), timeout=0):
        if final.exists() and partial.exists():
            raise SystemExit(f"Both {final} and {partial} exist. Keep both and check the cache before retrying.")
        target = final if final.exists() else partial
        print(f"Checking checkpoint files in {target}", flush=True)
        client = storage.Client.create_anonymous_client()
        try:
            blobs = list(client.list_blobs(BUCKET, prefix=PREFIX, timeout=60))
        except (Forbidden, Unauthorized):
            client = storage.Client()
            blobs = list(client.list_blobs(BUCKET, prefix=PREFIX, timeout=60))
        blobs = [blob for blob in blobs if not blob.name.endswith("/")]
        if not blobs or any(not blob.name.startswith(PREFIX) or not blob.crc32c for blob in blobs):
            raise SystemExit("Could not get the checkpoint file list and checksums from Cloud Storage.")

        for blob in tqdm(blobs, desc="Checking checkpoint files", unit="file"):
            relative = Path(blob.name.removeprefix(PREFIX))
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Invalid checkpoint file path: {blob.name}")
            recover_blob(blob, target / relative)
        if target == partial:
            partial.rename(final)
        print(f"Verified checkpoint: {final}")


if __name__ == "__main__":
    main()
