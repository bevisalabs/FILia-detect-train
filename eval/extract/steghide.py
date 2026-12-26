"""Steghide 0.5.1 header and content recovery without the passphrase (seed-space search).

Own implementation from the published description of Steghide's format and of its 32-bit
seed weakness (CVE-2021-27211, the idea behind stegseek); Steghide's source was read to
document the format (docs/STEGO-EXTRACTION.md §3). stegseek itself may be used for comparison
(licences never block, AGENTS rule 8).

How Steghide embeds into a JPEG:
  * samples   = all non-zero DCT coefficients (every component, DC included), in the order
                component -> block row -> block -> coefficient (natural order); a sample's
                embedded value is |c| mod 2. Steghide never turns a coefficient into 0, so the
                sample list of the stego file equals the cover's.
  * seed      = MD5(passphrase), its four little-endian 32-bit words XORed together;
  * selection = lazy Fisher-Yates permutation of the samples driven by an LCG
                (v = v * 1367208549 + 1 mod 2^32, r = floor(n * v / 2^32) in double precision);
  * bit i     = parity of the samples at positions 3i, 3i+1, 3i+2 of the permutation;
  * stream    = magic 0x73688D (24 bits) | version 0 (1 bit) | algorithm (5) | mode (3) |
                nplainbits (32) | plain or encrypted body. All fields LSB first.
  * body      = compressed flag (1) [| uncompressed bits (32), zlib stream] | checksum flag (1)
                [| CRC32 (32)] | file name, NUL-terminated | data.

The header is never encrypted, so the 2^32 seeds can be tried until the magic appears: that
proves an embedding, gives its size and encryption algorithm, and - when it was embedded with
``-e none`` - the whole content, all without knowing the passphrase. Encrypted content needs
the passphrase (only the empty one is tried; anything else is password guessing, which needs
an owner decision).
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

A, C = 1367208549, 1
MAGIC, MAGIC_BITS = 0x73688D, 24
HEADER_BITS = 24 + 1 + 5 + 3 + 32
ALGORITHMS = ["none", "twofish", "rijndael-128", "rijndael-192", "rijndael-256", "saferplus",
              "rc2", "xtea", "serpent", "safer-sk64", "safer-sk128", "cast-256", "loki97",
              "gost", "threeway", "cast-128", "blowfish", "des", "tripledes", "enigma",
              "arcfour", "panama", "wake"]
MODES = ["ecb", "cbc", "ofb", "cfb", "nofb", "ncfb", "ctr", "stream"]
# block size (bits) and whether the mode carries an IV, for the algorithms Steghide offers by
# default (libmcrypt); stream ciphers have block size 8 bits here
BLOCK_BITS = {"rijndael-128": 128, "rijndael-192": 192, "rijndael-256": 256, "twofish": 128,
              "serpent": 128, "saferplus": 128, "cast-256": 128, "loki97": 128,
              "safer-sk128": 64, "safer-sk64": 64, "rc2": 64, "xtea": 64, "gost": 64,
              "threeway": 96, "cast-128": 64, "blowfish": 64, "des": 64, "tripledes": 64,
              "arcfour": 8, "enigma": 8, "panama": 8, "wake": 8}
STREAM = {"arcfour", "enigma", "panama", "wake"}
MAX_BODY_BITS = 1 << 31

BINARY_ENV = "FDT_STEGHIDE_SEED"
BINARY_DEFAULT = Path(__file__).resolve().parents[2] / "tools/steghide-seed/target/release/steghide-seed"


# ----------------------------------------------------------------------------- samples


def sample_parities(path: str | Path) -> np.ndarray:
    """|c| mod 2 of every non-zero DCT coefficient, in Steghide's sample order (uint8)."""
    import jpeglib

    j = jpeglib.read_dct(str(path))
    comps = [c for c in (j.Y, j.Cb, j.Cr) if c is not None]
    if not comps:
        return np.zeros(0, np.uint8)
    samp = j.samp_factor  # rows: (v, h) per component (jpeglib's order; 4:2:2 is [[1, 2], ...])
    vmax = max(int(s[0]) for s in samp)
    hmax = max(int(s[1]) for s in samp)
    parts = []
    for i, c in enumerate(comps):
        v, h = int(samp[i][0]), int(samp[i][1])
        hb = -(-j.height * v // (8 * vmax))
        wb = -(-j.width * h // (8 * hmax))
        blk = np.asarray(c)[:hb, :wb].reshape(-1)  # row, block, natural-order coefficient
        nz = blk[blk != 0]
        parts.append((np.abs(nz.astype(np.int32)) & 1).astype(np.uint8))
    return np.concatenate(parts)


def seed_of(passphrase: str | bytes) -> int:
    pp = passphrase.encode() if isinstance(passphrase, str) else passphrase
    w = np.frombuffer(hashlib.md5(pp).digest(), "<u4")
    return int(w[0] ^ w[1] ^ w[2] ^ w[3])


# ----------------------------------------------------------------------------- selection


class Selector:
    """Steghide's pseudo-random permutation of n samples for one seed (lazy Fisher-Yates)."""

    def __init__(self, n: int, seed: int):
        self.n, self.v = n, seed & 0xFFFFFFFF
        self.swapped: dict[int, int] = {}
        self.out: list[int] = []

    def take(self, count: int) -> list[int]:
        """The next `count` sample indices."""
        sw, out, n = self.swapped, self.out, self.n
        start = len(out)
        if start + count > n:
            raise ValueError("selection exceeds the number of samples")
        v = self.v
        for j in range(start, start + count):
            v = (v * A + C) & 0xFFFFFFFF
            k = j + int(float(n - j) * (v / 4294967296.0))
            ak, aj = sw.get(k, k), sw.get(j, j)
            sw[k] = aj
            sw.pop(j, None)
            out.append(ak)
        self.v = v
        return out[start:]


def read_bits(par: np.ndarray, sel: Selector, nbits: int) -> np.ndarray:
    idx = np.asarray(sel.take(3 * nbits), np.int64).reshape(nbits, 3)
    return (par[idx].sum(axis=1) & 1).astype(np.uint8)


def _val(bits: np.ndarray) -> int:
    return int(sum(int(b) << i for i, b in enumerate(bits)))


def _bytes(bits: np.ndarray) -> bytes:
    """LSB-first bit string -> bytes (the last byte zero-padded)."""
    pad = (-len(bits)) % 8
    b = np.concatenate([bits, np.zeros(pad, np.uint8)]).reshape(-1, 8)
    return bytes((b << np.arange(8, dtype=np.uint8)).sum(axis=1).astype(np.uint8))


def _unbytes(data: bytes, nbits: int | None = None) -> np.ndarray:
    a = np.unpackbits(np.frombuffer(data, np.uint8), bitorder="little")
    return a if nbits is None else a[:nbits]


# ----------------------------------------------------------------------------- header + body


@dataclass
class Embedding:
    seed: int
    algorithm: str
    mode: str
    plain_bits: int
    body_bits: int
    encrypted: bool
    body: bytes = b""  # raw body (ciphertext when encrypted)
    compressed: bool | None = None
    checksum: int | None = None
    checksum_ok: bool | None = None
    file_name: str | None = None
    data: bytes | None = None
    notes: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        return {
            "seed": self.seed, "algorithm": self.algorithm, "mode": self.mode,
            "encrypted": self.encrypted, "plain_bytes": self.plain_bits // 8,
            "embedded_bytes": -(-self.body_bits // 8), "compressed": self.compressed,
            "checksum_ok": self.checksum_ok, "file_name": self.file_name,
            "data_bytes": None if self.data is None else len(self.data), "notes": self.notes,
        }


def encrypted_bits(algorithm: str, mode: str, plain_bits: int) -> int | None:
    """Size of the encrypted body as libmcrypt makes it (IV + whole blocks), or None."""
    if algorithm == "none":
        return plain_bits
    bs = BLOCK_BITS.get(algorithm)
    if bs is None:
        return None
    stream = algorithm in STREAM or mode in ("stream",)
    if stream and algorithm not in STREAM:
        return None
    blocks = -(-plain_bits // bs)
    iv = 0 if mode == "ecb" or algorithm in STREAM else bs
    return iv + blocks * bs


def parse_header(bits: np.ndarray) -> tuple[str, str, int] | None:
    if _val(bits[:24]) != MAGIC or bits[24] != 0:
        return None
    algo, mode, nplain = _val(bits[25:30]), _val(bits[30:33]), _val(bits[33:65])
    if algo >= len(ALGORITHMS):
        return None
    return ALGORITHMS[algo], MODES[mode], nplain


def decode(par: np.ndarray, seed: int) -> Embedding | None:
    """Full decode for one seed; None when the header is not a plausible Steghide header."""
    n = len(par)
    if 3 * HEADER_BITS >= n:
        return None
    sel = Selector(n, seed)
    head = parse_header(read_bits(par, sel, HEADER_BITS))
    if head is None:
        return None
    algo, mode, nplain = head
    # the body always holds 2 flag bits + a NUL byte; its length is 1 or 2 mod 8
    if nplain < 10 or nplain % 8 not in (1, 2):
        return None
    nbody = encrypted_bits(algo, mode, nplain)
    if nbody is None or 3 * (HEADER_BITS + nbody) >= n:
        return None  # does not fit into this cover: not a real embedding
    body = read_bits(par, sel, nbody)
    e = Embedding(seed=seed, algorithm=algo, mode=mode, plain_bits=nplain, body_bits=nbody,
                  encrypted=algo != "none", body=_bytes(body))
    if not e.encrypted:
        _parse_plain(e, body[:nplain])
    return e


def _crc32_mhash(data: bytes) -> int:
    """mhash's MHASH_CRC32 as Steghide stores it: CRC-32/BZIP2 (MSB first, not zlib's).

    Checked against a real Steghide 0.5.1 embedding (docs/STEGO-EXTRACTION.md §3)."""
    crc = 0xFFFFFFFF
    for b in data:
        crc ^= b << 24
        for _ in range(8):
            crc = ((crc << 1) ^ 0x04C11DB7) & 0xFFFFFFFF if crc & 0x80000000 else (crc << 1) & 0xFFFFFFFF
    return crc ^ 0xFFFFFFFF


def _parse_plain(e: Embedding, plain: np.ndarray, max_out: int = 64 << 20) -> None:
    pos = 0
    e.compressed = bool(plain[pos])
    pos += 1
    if e.compressed:
        nunc = _val(plain[pos : pos + 32])
        pos += 32
        if nunc > 8 * max_out:
            e.notes.append(f"declared uncompressed size {nunc // 8} bytes exceeds the limit")
            return
        try:
            d = zlib.decompressobj()
            raw = d.decompress(_bytes(plain[pos:]), max_out)
        except zlib.error as err:
            e.notes.append(f"zlib: {err}")
            return
        plain, pos = _unbytes(raw, nunc), 0
    has_crc = bool(plain[pos])
    pos += 1
    if has_crc:
        e.checksum = _val(plain[pos : pos + 32])
        pos += 32
    name = bytearray()
    while pos + 8 <= len(plain):
        ch = _val(plain[pos : pos + 8])
        pos += 8
        if ch == 0:
            break
        name.append(ch)
    e.file_name = name.decode("latin-1")
    rest = plain[pos:]
    if len(rest) % 8:
        e.notes.append("data length is not a whole number of bytes")
        return
    e.data = _bytes(rest)
    if has_crc:
        e.checksum_ok = e.checksum == _crc32_mhash(e.data)


# ----------------------------------------------------------------------------- search


def magic_ok(par: np.ndarray, seed: int) -> bool:
    """Exact check of the 25 seed-dependent header bits (magic + version) for one seed."""
    bits = read_bits(par, Selector(len(par), seed), 25)
    return _val(bits[:24]) == MAGIC and bits[24] == 0


def _search_numpy(par: np.ndarray, first: int, last: int, chunk: int = 1 << 18) -> list[int]:
    """Vectorised search (slow: for tests and small ranges). Seeds whose first positions may
    collide in the permutation are kept and settled by the exact check, so nothing is missed."""
    n = len(par)
    target = [(MAGIC >> i) & 1 for i in range(24)] + [0]
    found = []
    for s0 in range(first, last + 1, chunk):
        seeds = np.arange(s0, min(s0 + chunk, last + 1), dtype=np.uint64).astype(np.uint32)
        v = seeds.copy()
        keep = np.arange(len(seeds))
        odd = np.zeros(len(seeds), bool)
        ks: list[np.ndarray] = []
        j = 0
        with np.errstate(over="ignore"):
            for b in range(25):
                p = np.zeros(len(v), np.uint8)
                for _ in range(3):
                    v = (v * np.uint32(A) + np.uint32(C)).astype(np.uint32)
                    k = j + (float(n - j) * (v.astype(np.float64) / 4294967296.0)).astype(np.int64)
                    odd |= k < 3 * 25
                    for prev in ks:
                        odd |= prev == k
                    ks.append(k)
                    p ^= par[np.minimum(k, n - 1)]
                    j += 1
                ok = (p == target[b]) | odd
                v, keep, odd = v[ok], keep[ok], odd[ok]
                ks = [x[ok] for x in ks]
                if not len(v):
                    break
        found += [int(seeds[i]) for i, o in zip(keep, odd, strict=True) if not o or magic_ok(par, int(seeds[i]))]
    return found


def find_binary() -> str | None:
    cand = os.environ.get(BINARY_ENV) or str(BINARY_DEFAULT)
    return cand if Path(cand).is_file() and os.access(cand, os.X_OK) else shutil.which("steghide-seed")


def candidate_seeds(par: np.ndarray, threads: int = 1, first: int = 0,
                    last: int = 0xFFFFFFFF, timeout: int = 3600) -> list[int]:
    """Seeds whose first 25 bits are Steghide's magic + version (exact for the binary)."""
    binary = find_binary()
    if binary is None:
        if last - first > 1 << 26:
            raise RuntimeError("steghide-seed binary not built (tools/steghide-seed); the "
                               "numpy fallback only searches small ranges")
        return _search_numpy(par, first, last)
    with tempfile.NamedTemporaryFile(suffix=".par") as f:
        f.write(par.astype(np.uint8).tobytes())
        f.flush()
        r = subprocess.run([binary, f.name, str(threads), str(first), str(last)],
                           capture_output=True, text=True, timeout=timeout, check=True)
    return [int(x) for x in r.stdout.split()]


def search(par: np.ndarray, threads: int = 1, first: int = 0, last: int = 0xFFFFFFFF,
           extra_seeds: tuple[int, ...] = ()) -> list[Embedding]:
    """Every plausible embedding (normally zero or one) in the seed range."""
    out, seen = [], set()
    for s in list(extra_seeds) + candidate_seeds(par, threads, first, last):
        if s in seen:
            continue
        seen.add(s)
        e = decode(par, s)
        if e is not None:
            out.append(e)
    return out
