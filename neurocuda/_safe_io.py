"""Exclusive, atomic creation of output files (reports, optimized specs).

The content is written to a private temporary file in the target folder and then hard-linked to the final name.
os.link fails if the name exists (file, hard link, symlink, dangling symlink), so nothing is ever overwritten, and the
final name only ever appears with complete content: a failed or interrupted write leaves no file at the final path.
On filesystems without hard links, the final name is reserved with O_CREAT|O_EXCL and the complete temporary file is
moved over that reservation; on failure the reservation is removed.
"""
from __future__ import annotations

import os
import secrets
from pathlib import Path


class OutputExists(FileExistsError):
    pass


def create_new(path, write_fn) -> Path:
    """write_fn(tmp_path) must create tmp_path and write the complete content."""
    out = Path(path)
    if out.exists() or out.is_symlink():
        raise OutputExists(f"{out.name} exists; outputs never overwrite a file")
    if not out.parent.is_dir():
        raise FileNotFoundError(f"output folder {out.parent.name} does not exist")
    tmp = out.parent / f".{out.name}.{secrets.token_hex(8)}.partial"
    try:
        write_fn(tmp)
        try:
            os.link(tmp, out)
        except FileExistsError:
            raise OutputExists(f"{out.name} appeared while writing; not overwritten") from None
        except OSError:                                   # no hard links here: reserve, then replace the reservation
            fd = os.open(out, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            os.close(fd)
            try:
                os.replace(tmp, out)
            except BaseException:
                out.unlink(missing_ok=True)
                raise
    finally:
        tmp.unlink(missing_ok=True)
    return out


def write_new_text(path, text: str) -> Path:
    def w(tmp):
        with open(tmp, "x") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
    return create_new(path, w)
