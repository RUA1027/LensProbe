"""Random access into a *spanned* (multi-volume) ZIP archive.

The OmniLens2 release ships MixLib as ``split_MixLib.z01 .z02 .z03 .zip`` --
81 GB across four volumes.  Neither Python's ``zipfile`` nor Info-ZIP's ``unzip``
can read it properly: ``zipfile`` refuses multi-disk archives outright, and
``unzip`` silently reads only the final volume, which works for members that
happen to live there and fails with ``bad zipfile offset`` for everything else.
That failure mode is dangerous -- it extracts *some* files and skips others.

This module presents the volumes as one seekable stream, parses the (Zip64)
central directory itself, and reads members by name.  No 81 GB concatenation, no
temporary copy: a member anywhere in the archive costs one seek.

    with SpannedZip.open("H:/LensMind/split_MixLib.zip") as z:
        print(len(z.names))
        z.extract("MixLib_32401l40i/hybrid/ab/0001-1090.jpg", "out/")
"""

from __future__ import annotations

import io
import re
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

EOCD_SIG = b"PK\x05\x06"
EOCD64_SIG = b"PK\x06\x06"
EOCD64_LOC_SIG = b"PK\x06\x07"
CEN_SIG = b"PK\x01\x02"
LOC_SIG = b"PK\x03\x04"


class ConcatFile(io.RawIOBase):
    """Read-only seekable view over several files joined end to end."""

    def __init__(self, paths: Sequence[Path]) -> None:
        self._paths = [Path(p) for p in paths]
        self._sizes = [p.stat().st_size for p in self._paths]
        self._starts: List[int] = []
        total = 0
        for size in self._sizes:
            self._starts.append(total)
            total += size
        self.size = total
        self._handles: Dict[int, io.BufferedReader] = {}
        self._pos = 0

    # -- plumbing ----------------------------------------------------------
    def _handle(self, index: int) -> io.BufferedReader:
        handle = self._handles.get(index)
        if handle is None:
            handle = open(self._paths[index], "rb")
            self._handles[index] = handle
        return handle

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._pos = offset
        elif whence == io.SEEK_CUR:
            self._pos += offset
        elif whence == io.SEEK_END:
            self._pos = self.size + offset
        else:
            raise ValueError(f"bad whence {whence}")
        self._pos = max(0, min(self._pos, self.size))
        return self._pos

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self._pos
        out = bytearray()
        while n > 0 and self._pos < self.size:
            i = self._volume_of(self._pos)
            local = self._pos - self._starts[i]
            take = min(n, self._sizes[i] - local)
            handle = self._handle(i)
            handle.seek(local)
            chunk = handle.read(take)
            if not chunk:
                break
            out += chunk
            self._pos += len(chunk)
            n -= len(chunk)
        return bytes(out)

    def _volume_of(self, pos: int) -> int:
        lo, hi = 0, len(self._starts) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self._starts[mid] <= pos:
                lo = mid
            else:
                hi = mid - 1
        return lo

    def close(self) -> None:
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()
        super().close()

    @property
    def volume_starts(self) -> List[int]:
        return list(self._starts)


@dataclass
class Entry:
    name: str
    method: int
    compressed_size: int
    uncompressed_size: int
    header_offset: int
    disk: int
    crc: int


class SpannedZip:
    """Central-directory reader for a (possibly spanned, possibly Zip64) archive."""

    def __init__(self, paths: Sequence[Path]) -> None:
        self.paths = [Path(p) for p in paths]
        self.file = ConcatFile(self.paths)
        self.entries: Dict[str, Entry] = {}
        self._read_central_directory()

    # -- construction ------------------------------------------------------
    @classmethod
    def open(cls, last_volume: str | Path) -> "SpannedZip":
        """Open an archive given its final ``.zip`` volume.

        Sibling ``.z01``, ``.z02`` ... volumes are picked up automatically and
        ordered before it, which is the layout the release uses.
        """
        last = Path(last_volume)
        siblings = sorted(
            (p for p in last.parent.iterdir()
             if p.stem == last.stem and re.fullmatch(r"\.z\d+", p.suffix, re.IGNORECASE)),
            key=lambda p: int(p.suffix[2:]),
        )
        return cls(siblings + [last])

    def close(self) -> None:
        self.file.close()

    def __enter__(self) -> "SpannedZip":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @property
    def names(self) -> List[str]:
        return list(self.entries)

    def __contains__(self, name: str) -> bool:
        return name in self.entries

    def __len__(self) -> int:
        return len(self.entries)

    # -- central directory -------------------------------------------------
    def _find_eocd(self) -> int:
        tail = min(self.file.size, 1 << 16)
        self.file.seek(self.file.size - tail)
        blob = self.file.read(tail)
        pos = blob.rfind(EOCD_SIG)
        if pos < 0:
            raise ValueError("no end-of-central-directory record found")
        return self.file.size - tail + pos

    def _abs(self, disk: int, offset: int) -> int:
        """Volume-relative offset -> absolute position in the concatenated view.

        A spanned archive records every offset relative to the start of the
        volume it lives on, together with that volume's number.  Getting this
        wrong is what makes ``unzip`` read garbage for members outside the last
        volume.
        """
        starts = self.file.volume_starts
        if disk < 0 or disk >= len(starts):
            raise ValueError(f"entry claims volume {disk}, but {len(starts)} were opened")
        return starts[disk] + offset

    def _read_central_directory(self) -> None:
        eocd_at = self._find_eocd()
        self.file.seek(eocd_at)
        eocd = self.file.read(22)
        n_entries = struct.unpack("<H", eocd[10:12])[0]
        cen_size = struct.unpack("<I", eocd[12:16])[0]
        cen_off = struct.unpack("<I", eocd[16:20])[0]
        cen_disk = struct.unpack("<H", eocd[6:8])[0]

        # Zip64 whenever the 16/32-bit fields saturate -- always here
        # (388k entries, 81 GB).
        self.file.seek(eocd_at - 20)
        loc = self.file.read(20)
        if loc[:4] == EOCD64_LOC_SIG:
            loc_disk = struct.unpack("<I", loc[4:8])[0]
            loc_off = struct.unpack("<Q", loc[8:16])[0]
            self.file.seek(self._abs(loc_disk, loc_off))
            head = self.file.read(56)
            if head[:4] != EOCD64_SIG:
                raise ValueError("Zip64 locator does not point at a Zip64 EOCD record")
            cen_disk = struct.unpack("<I", head[20:24])[0]
            n_entries = struct.unpack("<Q", head[32:40])[0]
            cen_size = struct.unpack("<Q", head[40:48])[0]
            cen_off = struct.unpack("<Q", head[48:56])[0]

        cen_at = self._abs(cen_disk, cen_off)
        self.file.seek(cen_at)
        if self.file.read(4) != CEN_SIG:
            raise ValueError(
                f"no central directory at volume {cen_disk} offset {cen_off} -- "
                "the volumes may be incomplete or out of order"
            )
        self.file.seek(cen_at)
        self._parse_central(self.file.read(cen_size), n_entries)

    def _parse_central(self, blob: bytes, n_entries: int) -> None:
        pos = 0
        for _ in range(n_entries):
            if blob[pos : pos + 4] != CEN_SIG:
                break
            method = struct.unpack("<H", blob[pos + 10 : pos + 12])[0]
            crc = struct.unpack("<I", blob[pos + 16 : pos + 20])[0]
            csize = struct.unpack("<I", blob[pos + 20 : pos + 24])[0]
            usize = struct.unpack("<I", blob[pos + 24 : pos + 28])[0]
            name_len = struct.unpack("<H", blob[pos + 28 : pos + 30])[0]
            extra_len = struct.unpack("<H", blob[pos + 30 : pos + 32])[0]
            comment_len = struct.unpack("<H", blob[pos + 32 : pos + 34])[0]
            disk = struct.unpack("<H", blob[pos + 34 : pos + 36])[0]
            offset = struct.unpack("<I", blob[pos + 42 : pos + 46])[0]

            name = blob[pos + 46 : pos + 46 + name_len].decode("utf-8", "replace")
            extra = blob[pos + 46 + name_len : pos + 46 + name_len + extra_len]
            usize, csize, offset, disk = _apply_zip64(extra, usize, csize, offset, disk)
            self.entries[name] = Entry(name, method, csize, usize, offset, disk, crc)
            pos += 46 + name_len + extra_len + comment_len

    # -- member access -----------------------------------------------------
    def read(self, name: str) -> bytes:
        entry = self.entries.get(name)
        if entry is None:
            raise KeyError(name)
        start = self._abs(entry.disk, entry.header_offset)
        self.file.seek(start)
        head = self.file.read(30)
        if head[:4] != LOC_SIG:
            raise ValueError(
                f"bad local header for {name!r} at volume {entry.disk} offset "
                f"{entry.header_offset} -- volume order or offset convention is wrong"
            )
        name_len = struct.unpack("<H", head[26:28])[0]
        extra_len = struct.unpack("<H", head[28:30])[0]
        self.file.seek(start + 30 + name_len + extra_len)
        raw = self.file.read(entry.compressed_size)
        if entry.method == 0:
            data = raw
        elif entry.method == 8:
            data = zlib.decompress(raw, -15)
        else:
            raise ValueError(f"unsupported compression method {entry.method} for {name!r}")
        if entry.crc and zlib.crc32(data) & 0xFFFFFFFF != entry.crc:
            raise ValueError(f"CRC mismatch for {name!r}")
        return data

    def extract(self, name: str, dest_dir: str | Path, flat: bool = True) -> Path:
        data = self.read(name)
        target = Path(dest_dir) / (Path(name).name if flat else name)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return target


def _apply_zip64(extra: bytes, usize: int, csize: int, offset: int, disk: int):
    """Replace saturated 32/16-bit fields from the Zip64 extra field."""
    pos = 0
    while pos + 4 <= len(extra):
        tag, size = struct.unpack("<HH", extra[pos : pos + 4])
        body = extra[pos + 4 : pos + 4 + size]
        if tag == 0x0001:
            cursor = 0
            if usize == 0xFFFFFFFF and cursor + 8 <= len(body):
                usize = struct.unpack("<Q", body[cursor : cursor + 8])[0]
                cursor += 8
            if csize == 0xFFFFFFFF and cursor + 8 <= len(body):
                csize = struct.unpack("<Q", body[cursor : cursor + 8])[0]
                cursor += 8
            if offset == 0xFFFFFFFF and cursor + 8 <= len(body):
                offset = struct.unpack("<Q", body[cursor : cursor + 8])[0]
                cursor += 8
            if disk == 0xFFFF and cursor + 4 <= len(body):
                disk = struct.unpack("<I", body[cursor : cursor + 4])[0]
            break
        pos += 4 + size
    return usize, csize, offset, disk


__all__ = ["SpannedZip", "ConcatFile", "Entry"]
