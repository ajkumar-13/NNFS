"""Fetch the California housing archive and keep it only if its SHA-256 is the expected one.

    uv run --no-dev python scripts/download_california_housing.py
    uv run --no-dev python scripts/download_california_housing.py --data-dir D:\\cal_housing

This is the only code in the project that opens a network connection. An archive that is already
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

from california_housing_regression import data
from california_housing_regression.data import DEFAULT_DATA_DIR, DatasetFile, sha256_of
from california_housing_regression.files import make_printing_safe

# The copy of the StatLib archive that scikit-learn's own loader downloads.
ARCHIVE_URL = "https://ndownloader.figshare.com/files/5976036"
TIMEOUT_SECONDS = 60
CHUNK_BYTES = 1 << 14
MAX_FAILURES = 5
PAUSE_SECONDS = 2
PROGRESS_FROM_BYTES = 1_000_000


class DownloadError(Exception):
    """The archive could not be fetched, or what arrived is not the expected file."""


class _HttpsRedirects(urllib.request.HTTPRedirectHandler):
    """Follow a redirect only to an https address. Python alone would also follow one to http."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.lower().startswith("https://"):
            raise DownloadError(
                f"{req.full_url} redirects to {newurl}, which is not https; stopped"
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def open_https(request: urllib.request.Request, timeout: float):
    """``urllib.request.urlopen``, except that every redirect must lead to an https address."""
    return urllib.request.build_opener(_HttpsRedirects).open(request, timeout=timeout)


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
    url: str = ARCHIVE_URL,
    archive: DatasetFile | None = None,
    opener: Callable | None = None,
    log: Callable[[str], None] = print,
) -> Path:
    """Make ``data_dir`` hold the archive, fetching it from ``url`` if it is absent.

    ``opener`` is called as ``opener(request, timeout=seconds)`` and defaults to
    :func:`open_https`; the tests pass a stand-in so that they never touch the network.
    """
    if not url.startswith("https://"):
        raise DownloadError(f"the URL must start with https://, got {url}")
    spec = data.ARCHIVE if archive is None else archive
    opener = open_https if opener is None else opener
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    path = data_dir / spec.name
    if path.exists():
        found = sha256_of(path)
        if found != spec.sha256:
            raise DownloadError(
                f"{path} exists but is not the expected file: its SHA-256 is {found}, "
                f"expected {spec.sha256}. Move or delete it and run the download again."
            )
        log(f"  {spec.name}: already present, checksum ok")
        return path

    log(f"  {spec.name}: downloading {spec.size:,} bytes")
    partial = path.with_name(f"{path.name}.{os.getpid()}.part")
    try:
        _fetch(url, partial, spec, opener, log)
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)
    log(f"  {spec.name}: checksum ok")
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python scripts/download_california_housing.py",
        description="Fetch the California housing archive and check it against its SHA-256.",
    )
    parser.add_argument(
        "--data-dir",
        default=DEFAULT_DATA_DIR,
        help="directory to hold the archive, created if absent (default: %(default)s)",
    )
    parser.add_argument(
        "--url",
        default=ARCHIVE_URL,
        help="https address that serves the archive (default: %(default)s)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    make_printing_safe()
    args = build_parser().parse_args(argv)
    print(f"California housing into {args.data_dir}")
    try:
        download(data_dir=args.data_dir, url=args.url)
    except (DownloadError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print("the archive is present and checked")
    return 0


if __name__ == "__main__":
    sys.exit(main())
