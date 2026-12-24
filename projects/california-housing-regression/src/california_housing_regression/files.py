"""Write a file whole or not at all, and print names that the screen cannot show.

A command that worked for a minute should not lose its result at the last step. So a new file is
opened before the work starts, under a temporary name beside its target, and gets its real name
only when it is complete. A target that cannot be written is therefore reported at once, and a run
that is interrupted leaves the old file as it was.
"""

from __future__ import annotations

import contextlib
import os
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO

# How long to wait for a target that another program holds open, for example a second training.
REPLACE_SECONDS = 10.0
PAUSE_SECONDS = 0.05


def target_problem(path: Path) -> str | None:
    """Why no file can be written at ``path``, or ``None`` when nothing speaks against it."""
    # On Windows, con.npz opens a device, and ab:c.npz a hidden part of a file named ab. Only there
    # does Python have the function isreserved.
    is_reserved = getattr(os.path, "isreserved", None)
    if is_reserved is not None and (":" in path.name or is_reserved(path)):
        return f"{path} has a name that Windows does not allow for a file"
    if path.is_dir():
        return f"{path} is a directory, not a file"
    if path.exists() and not os.access(path, os.W_OK):
        return f"{path} is write-protected"
    return None


@contextlib.contextmanager
def replacing(path: str | Path) -> Iterator[BinaryIO]:
    """Give the block a new binary file, and name it ``path`` once the block has ended well.

    The temporary name holds the process id, so two runs with the same target do not write into
    each other's file; the one that ends last wins. If the block fails, ``path`` stays as it was and
    the temporary file is removed. Only a complete file that cannot be renamed is kept, and the
    error says where it is.
    """
    path = Path(path)
    partial = path.with_name(f"{path.name}.{os.getpid()}.part")
    complete = False
    try:
        with open(partial, "wb") as handle:
            yield handle
        complete = True
    finally:
        if not complete:
            with contextlib.suppress(OSError):
                partial.unlink(missing_ok=True)
    try:
        _replace(partial, path)
    except OSError as error:
        raise OSError(
            f"cannot replace {path}: {error.strerror or error}. The finished file is {partial}; "
            "rename it to use it"
        ) from error
    except KeyboardInterrupt as interrupt:
        if partial.exists():
            interrupt.add_note(f"The finished file is {partial}; rename it to use it")
        raise


def _replace(partial: Path, path: Path) -> None:
    """Rename ``partial`` to ``path``, and try again while Windows refuses because it is in use."""
    deadline = time.monotonic() + REPLACE_SECONDS
    while True:
        try:
            os.replace(partial, path)
            return
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(PAUSE_SECONDS)


def make_printing_safe() -> None:
    """Let ``print`` write letters that the output cannot hold as escapes, and not fail on them.

    When the output goes to a file, Windows often uses an encoding without, say, Cyrillic letters.
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
