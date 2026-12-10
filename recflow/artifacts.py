"""File fingerprints for experiment manifests."""

from hashlib import sha256


def file_sha256(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()
