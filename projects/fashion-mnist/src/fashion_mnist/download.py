"""Fetch the four Fashion-MNIST files and keep only those whose SHA-256 is the expected one.

    uv run --no-dev python scripts/download_fashion_mnist.py
    uv run --no-dev python scripts/download_fashion_mnist.py --data-dir D:\\datasets\\fashion-mnist

This is the only code in the project that opens a network connection. A file that is already
present with the right checksum is left alone, so the command is safe to repeat. A download is
written beside its destination under a ``.part`` name and moved into place only after its size and
checksum match, so an interrupted or tampered download never looks like the dataset.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import os
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

from fashion_mnist import data, make_output_safe
from fashion_mnist.data import DEFAULT_DATA_DIR, DatasetFile, sha256_of

# The bucket of the dataset's authors, Zalando Research, addressed over https.
MIRROR = "https://fashion-mnist.s3.eu-central-1.amazonaws.com/"
TIMEOUT_SECONDS = 60
CHUNK_BYTES = 1 << 14
MAX_FAILURES = 5
PAUSE_SECONDS = 2
PROGRESS_FROM_BYTES = 1_000_000


class DownloadError(Exception):
    """A file could not be fetched, or what arrived is not the expected file."""


class _HttpsOnly(urllib.request.HTTPRedirectHandler):
    """Follow a redirect only to another https address. Python alone would also accept http."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.lower().startswith("https://"):
            raise DownloadError(f"{req.full_url} redirects to {newurl}, which is not https")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def open_https(request: urllib.request.Request, timeout: float):
    """Open a request, and refuse to be led away from https."""
    return urllib.request.build_opener(_HttpsOnly).open(request, timeout=timeout)


def _fetch(
    url: str, destination: Path, spec: DatasetFile, opener: Callable, log: Callable[[str], None]
) -> None:
    """Stream ``url`` into ``destination``, refusing anything but the expected bytes.

    When the connection breaks, the next request asks for the missing rest only. The function gives
    up after :data:`MAX_FAILURES` attempts in a row that bring nothing new.
    """
    digest = hashlib.sha256()
    received = most = failures = 0
    with open(destination, "wb") as out:
        while received < spec.size:
            problem: Exception | None = None
            try:
                request = urllib.request.Request(url)
                if received:
                    request.add_header("Range", f"bytes={received}-")
                with opener(request, timeout=TIMEOUT_SECONDS) as response:
                    if received and response.status != 206:  # the server starts from the beginning
                        out.seek(0)
                        out.truncate()
                        digest = hashlib.sha256()
                        received = 0
                    while chunk := response.read(CHUNK_BYTES):
                        tenth = 10 * received // spec.size
                        received += len(chunk)
                        if received > spec.size:
                            raise DownloadError(
                                f"{url} sent more than the expected {spec.size:,} bytes; stopped"
                            )
                        digest.update(chunk)
                        try:
                            out.write(chunk)
                        except OSError as error:
                            raise DownloadError(
                                f"could not write {destination}: {error}"
                            ) from error
                        if spec.size > PROGRESS_FROM_BYTES and 10 * received // spec.size > tenth:
                            log(f"    {100 * received // spec.size} percent")
            except urllib.error.HTTPError as error:
                if error.code < 500:  # the server refuses, and will do so again
                    raise DownloadError(f"could not fetch {url}: {error}") from error
                problem = error
            except (OSError, http.client.HTTPException) as error:
                problem = error
            if received >= spec.size:
                break
            failures = 0 if received > most else failures + 1
            most = max(most, received)
            if failures == MAX_FAILURES:
                if problem is None:
                    raise DownloadError(f"{url} sent {received:,} bytes, expected {spec.size:,}")
                raise DownloadError(f"could not fetch {url}: {problem}") from problem
            log(f"    interrupted at {received:,} bytes; trying to continue")
            time.sleep(PAUSE_SECONDS)
    if digest.hexdigest() != spec.sha256:
        raise DownloadError(
            f"{url} has SHA-256 {digest.hexdigest()}, expected {spec.sha256}; the file was not kept"
        )


def download(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    base_url: str = MIRROR,
    files: dict[str, DatasetFile] | None = None,
    opener: Callable | None = None,
    log: Callable[[str], None] = print,
) -> list[Path]:
    """Make ``data_dir`` hold every dataset file, fetching those that are absent.

    ``opener`` is called as ``opener(request, timeout=seconds)`` and defaults to
    :func:`open_https`; the tests pass a stand-in so that they never touch the network.
    """
    if not base_url.startswith("https://"):
        raise DownloadError(f"the base URL must start with https://, got {base_url}")
    if not base_url.endswith("/"):
        base_url += "/"
    files = data.FASHION_MNIST_FILES if files is None else files
    opener = open_https if opener is None else opener
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    paths = []
    for spec in files.values():
        path = data_dir / spec.name
        if path.exists():
            found = sha256_of(path)
            if found != spec.sha256:
                raise DownloadError(
                    f"{path} exists but is not the expected file: its SHA-256 is {found}, "
                    f"expected {spec.sha256}. Move or delete it and run the download again."
                )
            log(f"  {spec.name}: already present, checksum ok")
        else:
            log(f"  {spec.name}: downloading {spec.size:,} bytes")
            partial = path.with_name(f"{path.name}.{os.getpid()}.part")
            try:
                _fetch(base_url + spec.name, partial, spec, opener, log)
                os.replace(partial, path)
            finally:
                partial.unlink(missing_ok=True)
            log(f"  {spec.name}: checksum ok")
        paths.append(path)
    return paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python scripts/download_fashion_mnist.py",
        description="Fetch the four Fashion-MNIST files and check each against its SHA-256.",
    )
    parser.add_argument(
        "--data-dir",
        default=DEFAULT_DATA_DIR,
        help="directory to hold the files, created if absent (default: %(default)s)",
    )
    parser.add_argument(
        "--base-url",
        default=MIRROR,
        help="https mirror that serves the four files (default: %(default)s)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    make_output_safe()
    args = build_parser().parse_args(argv)
    print(f"Fashion-MNIST into {args.data_dir}")
    try:
        download(data_dir=args.data_dir, base_url=args.base_url)
    except (DownloadError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print("all four files present and checked")
    return 0


if __name__ == "__main__":
    sys.exit(main())
