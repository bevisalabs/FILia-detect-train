"""Data manifests: ``data/*.toml``.

A manifest lists every external file we use, with where it comes from, its SHA-256 and its
licence. Data never goes into git; the manifest does.

Format::

    [manifest]
    name = "covers-openimages-starter"
    family = "openimages"            # cover source family, used for leave-one-source-out splits
    kind = "cover"                   # cover | attack | names | ...
    ship_ok = true                   # may weights trained on this go into the default build?
    description = "..."

    [[item]]
    id = "fe600639ac5f36c1"
    url = "https://open-images-dataset.s3.amazonaws.com/validation/fe600639ac5f36c1.jpg"
    sha256 = "..."
    licence = "CC-BY-2.0"
    label = "clean"
    family = "openimages"            # optional, defaults to manifest.family
    attribution = "Author, title, landing URL"
"""

from __future__ import annotations

import hashlib
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

# Licences whose outputs may be used for the default (shipped, MIT/Apache) build.
# See docs/PLAN.md "Open decisions" and research/media-content/1-model-training.md §4.
PERMISSIVE_LICENCES = frozenset(
    {"CC0-1.0", "PD", "CC-BY-2.0", "CC-BY-3.0", "CC-BY-4.0", "MIT", "Apache-2.0", "OWN"}
)


@dataclass(frozen=True)
class Item:
    id: str
    url: str
    sha256: str
    licence: str
    label: str
    family: str
    attribution: str = ""


@dataclass
class Manifest:
    name: str
    family: str
    kind: str
    ship_ok: bool
    description: str
    items: list[Item] = field(default_factory=list)
    path: Path | None = None


def load(path: str | Path) -> Manifest:
    path = Path(path)
    with path.open("rb") as f:
        raw = tomllib.load(f)
    head = raw.get("manifest", {})
    family = head.get("family", path.stem)
    items = []
    seen = set()
    for it in raw.get("item", []):
        item = Item(
            id=str(it["id"]),
            url=str(it["url"]),
            sha256=str(it.get("sha256", "")).lower(),
            licence=str(it["licence"]),
            label=str(it.get("label", "clean")),
            family=str(it.get("family", family)),
            attribution=str(it.get("attribution", "")),
        )
        if item.id in seen:
            raise ValueError(f"{path}: duplicate item id {item.id}")
        if item.sha256 and len(item.sha256) != 64:
            raise ValueError(f"{path}: item {item.id} has a malformed sha256")
        seen.add(item.id)
        items.append(item)
    m = Manifest(
        name=head.get("name", path.stem),
        family=family,
        kind=head.get("kind", "cover"),
        ship_ok=bool(head.get("ship_ok", False)),
        description=head.get("description", ""),
        items=items,
        path=path,
    )
    if m.ship_ok:
        bad = sorted({i.licence for i in items} - PERMISSIVE_LICENCES)
        if bad:
            raise ValueError(f"{path}: ship_ok=true but non-permissive licences present: {bad}")
    return m


def sha256_file(path: str | Path, bufsize: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(bufsize):
            h.update(chunk)
    return h.hexdigest()


def _toml_str(s: str) -> str:
    out = s.replace("\\", "\\\\").replace('"', '\\"')
    out = "".join(c if c.isprintable() else f"\\u{ord(c):04x}" for c in out)
    return f'"{out}"'


def dump(m: Manifest, path: str | Path) -> None:
    """Write a manifest. Small hand-rolled TOML writer (no extra dependency)."""
    lines = [
        "# Generated manifest. Data is NOT in git; only url + sha256 + licence.",
        "[manifest]",
        f"name = {_toml_str(m.name)}",
        f"family = {_toml_str(m.family)}",
        f"kind = {_toml_str(m.kind)}",
        f"ship_ok = {'true' if m.ship_ok else 'false'}",
        f"description = {_toml_str(m.description)}",
        "",
    ]
    for it in m.items:
        lines += [
            "[[item]]",
            f"id = {_toml_str(it.id)}",
            f"url = {_toml_str(it.url)}",
            f"sha256 = {_toml_str(it.sha256)}",
            f"licence = {_toml_str(it.licence)}",
            f"label = {_toml_str(it.label)}",
        ]
        if it.family != m.family:
            lines.append(f"family = {_toml_str(it.family)}")
        if it.attribution:
            lines.append(f"attribution = {_toml_str(it.attribution)}")
        lines.append("")
    Path(path).write_text("\n".join(lines), encoding="utf-8")
