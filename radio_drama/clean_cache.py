"""Remove stale items from TTS production cache directories.

A ``.wav.cache`` directory holds many render items; each item is named
``{collection}_{label}_{sha256hex}.{subtype}`` (e.g. ``.wav`` + ``.meta``).
The 64-hex hash is the item identity, so every sibling file that shares the
stem belongs to the same item. An item is "hot" while any of its files is
recently dated: the shared cache refreshes the ``.meta`` mtime on every read
(see ``radio_drama.tts_cache``), so the newest mtime across an item's files is
its last-used time. This cleaner deletes items whose newest file is older than
``--age``.

Refuses to run on a directory that would be left empty, so a stale-cache bug or
a wrong ``--age`` cannot wipe the whole cache.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

# A cache item's name is ``{stem}.{subtype}`` where the stem ends in a 64-hex
# sha256 (``cache_hash``). We key items by that stem so all sibling subtypes
# (``.wav``, ``.meta``, ``.json``, ``.trace.jsonl``, ...) of one render land in
# the same bucket and are deleted together.
_ITEM_KEY_RE = re.compile(r"^(?P<key>.+_[0-9a-f]{64})\.")


@dataclass
class ItemPlan:
    """One cache item (all files sharing a stem) and its newest mtime."""

    stem: str
    paths: list[Path]
    newest: float


@dataclass
class DirPlan:
    """The set of cache items in one directory plus the stale subset."""

    directory: Path
    items: list[ItemPlan]
    stale: list[ItemPlan]

    @property
    def would_empty(self) -> bool:
        """True if removing every stale item would leave no items at all."""
        return bool(self.items) and len(self.stale) == len(self.items)


def parse_age(value: str) -> float:
    """Parse a duration like ``90s``, ``10m``, ``1h``, ``2d`` into seconds.

    A bare number is treated as seconds.
    """
    match = re.fullmatch(r"(\d+(?:\.\d+)?)([smhd]?)", value.strip())
    if match is None:
        raise argparse.ArgumentTypeError(
            f"age {value!r} must be a duration like 90s, 10m, 1h, or 2d "
            "(a bare number is seconds)"
        )
    quantity = float(match.group(1))
    factor = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}.get(match.group(2), 1.0)
    if quantity <= 0:
        raise argparse.ArgumentTypeError("age must be positive")
    return quantity * factor


def plan_directory(directory: Path, cutoff: float) -> DirPlan:
    """Group ``directory`` into cache items and mark the stale ones.

    A file counts as a cache item only if its name embeds a 64-hex item stem;
    directories and other files (normalised-voice subdirs, stray logs, ...) are
    left alone. An item is stale when its newest file is older than ``cutoff``.
    """
    by_stem: dict[str, list[Path]] = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file():
            continue
        match = _ITEM_KEY_RE.match(path.name)
        if match is None:
            continue
        by_stem.setdefault(match.group("key"), []).append(path)

    items = [
        ItemPlan(stem=stem, paths=paths, newest=max(p.stat().st_mtime for p in paths))
        for stem, paths in sorted(by_stem.items())
    ]
    stale = [item for item in items if item.newest < cutoff]
    return DirPlan(directory=directory, items=items, stale=stale)


def execute_plan(plan: DirPlan) -> int:
    """Delete every stale item's files. Returns the number of files removed."""
    removed = 0
    for item in plan.stale:
        for path in item.paths:
            path.unlink()
            removed += 1
    return removed


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="radio_drama.clean_cache",
        description=(
            "Remove stale TTS cache items from one or more cache directories. "
            "An item is removed when none of its files has been modified within "
            "the last --age. Refuses to empty a directory."
        ),
    )
    parser.add_argument(
        "cache_dirs",
        nargs="+",
        metavar="DIR",
        type=Path,
        help="cache directory to clean (a production .wav.cache directory).",
    )
    parser.add_argument(
        "--age",
        type=parse_age,
        default=3600.0,
        help=(
            "remove items untouched for longer than this (default: 1 hour); "
            "accepts 90s, 10m, 1h, 2d, or bare seconds"
        ),
    )
    args = parser.parse_args(argv)

    missing = [d for d in args.cache_dirs if not d.is_dir()]
    if missing:
        for directory in missing:
            print(f"error: not a directory: {directory}", file=sys.stderr)
        raise SystemExit(1)

    cutoff = time.time() - args.age
    plans = [plan_directory(directory, cutoff) for directory in args.cache_dirs]

    blockers = [plan for plan in plans if plan.would_empty]
    if blockers:
        for plan in blockers:
            print(
                f"error: refusing to delete the entire cache in {plan.directory}: "
                f"all {len(plan.items)} item(s) are older than {args.age:.0f}s",
                file=sys.stderr,
            )
        raise SystemExit(1)

    for plan in plans:
        removed = execute_plan(plan)
        kept = len(plan.items) - len(plan.stale)
        print(
            f"{plan.directory}: removed {removed} file(s) "
            f"across {len(plan.stale)} stale item(s); {kept} item(s) kept"
        )


if __name__ == "__main__":
    main()
