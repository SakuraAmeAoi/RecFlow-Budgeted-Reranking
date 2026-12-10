"""分段下载作者发布的 RecFlow 曝光包，按字节范围与全包 SHA256 验证。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
import subprocess
from time import time_ns

from recflow.artifacts import file_sha256

LENGTH = 1266626762
SHA256 = "dcdabb81bcb62ab91123582baf53d19c19f4b533434e2ce4f8ca9edab488d276"
CHUNK = 32 * 1024 * 1024
PATH = "/datasets/qi6776/Recflow/resolve/main/recflow/realshow.tar.gz"


def fetch(directory, number, host):
    first = number * CHUNK
    last = min(first + CHUNK, LENGTH) - 1
    size = last - first + 1
    destination = directory / f"{number:03d}.bin"
    if destination.is_file() and destination.stat().st_size == size:
        return destination
    part = destination.with_suffix(".partial")
    header = destination.with_suffix(".http")
    for attempt in range(3):
        # Each URL is unique to this range and attempt, including when retrying a CDN redirect.
        url = f"https://{host}{PATH}?part={number}-{time_ns()}"
        checked = subprocess.run([
            "curl.exe", "-4", "-L", "--fail", "--silent", "--show-error", "--range", f"{first}-{last}",
            "--connect-timeout", "12", "--max-time", "240", "--max-filesize", str(size),
            "--dump-header", str(header), "--output", str(part), url,
        ], check=False)
        if checked.returncode == 0 and part.stat().st_size == size:
            lines = header.read_text(encoding="latin1").lower().splitlines()
            if f"content-range: bytes {first}-{last}/{LENGTH}" in [line.strip() for line in lines]:
                part.replace(destination)
                print(f"chunk {number:03d}: {size:,}", flush=True)
                return destination
    raise RuntimeError(f"Failed to download range {first}-{last}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--host", choices=["huggingface.co", "hf-mirror.com"], default="huggingface.co")
    args = parser.parse_args()
    target = args.directory / "realshow.tar.gz"
    if target.exists():
        if file_sha256(target) != SHA256:
            raise ValueError("Existing archive hash differs")
        return
    pieces = args.directory / "pieces"
    pieces.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.workers) as pool:
        chunks = list(pool.map(lambda i: fetch(pieces, i, args.host), range((LENGTH + CHUNK - 1) // CHUNK)))
    temporary = target.with_suffix(".assembling")
    with temporary.open("xb") as handle:
        for chunk in chunks:
            with chunk.open("rb") as source:
                copyfileobj(source, handle, length=1024 * 1024)
    with temporary.open("rb") as handle:
        digest = file_digest(handle, "sha256").hexdigest()
    if digest != SHA256:
        raise ValueError(f"Assembled archive hash differs: {digest}")
    temporary.rename(target)
    print(f"Verified SHA256 {digest}", flush=True)


if __name__ == "__main__":
    main()
