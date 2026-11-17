from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import pytest

from radio_drama.clean_cache import execute_plan, main, parse_age, plan_directory


HEX = "a" * 64  # a valid 64-hex item stem suffix


def _item(directory: Path, stem: str, subtypes=("wav", "meta"), mtime: float | None = None):
    """Create one cache item (all sibling subtypes) and return its file paths."""
    paths = []
    for sub in subtypes:
        path = directory / f"{stem}.{sub}"
        path.write_text("x", encoding="utf-8")
        paths.append(path)
    if mtime is not None:
        for path in paths:
            os.utime(path, (mtime, mtime))
    return paths


def test_parse_age():
    assert parse_age("90s") == 90.0
    assert parse_age("10m") == 600.0
    assert parse_age("2h") == 7200.0
    assert parse_age("1d") == 86400.0
    assert parse_age("3600") == 3600.0  # bare number is seconds
    with pytest.raises(argparse.ArgumentTypeError):
        parse_age("soon")
    with pytest.raises(argparse.ArgumentTypeError):
        parse_age("0h")


def test_removes_only_stale_items(tmp_path):
    directory = tmp_path / "cache"
    directory.mkdir()
    now = time.time()
    fresh = _item(directory, f"vibevoice_fresh_{HEX}", mtime=now - 10)
    stale = _item(directory, f"qwentts_stale_{HEX}", mtime=now - 10_000)
    stray = directory / "notes.txt"
    stray.write_text("x")

    plan = plan_directory(directory, cutoff=now - 3600)
    assert len(plan.items) == 2, "a stray non-item file must not count as an item"
    assert not plan.would_empty
    execute_plan(plan)

    assert all(p.exists() for p in fresh)
    assert all(not p.exists() for p in stale)
    assert stray.exists()


def test_item_deletes_all_subtypes_together(tmp_path):
    directory = tmp_path / "cache"
    directory.mkdir()
    now = time.time()
    stale = _item(
        directory,
        f"vibevoice_x_{HEX}",
        subtypes=("wav", "meta", "json", "trace.jsonl"),
        mtime=now - 10_000,
    )
    fresh = _item(directory, f"qwentts_y_{HEX}", mtime=now - 10)

    plan = plan_directory(directory, cutoff=now - 3600)
    assert len(plan.items) == 2, "same-stem subtypes must group into one item"
    execute_plan(plan)

    assert all(not p.exists() for p in stale)
    assert all(p.exists() for p in fresh)


def test_refuses_to_empty_cache(tmp_path):
    directory = tmp_path / "cache"
    directory.mkdir()
    now = time.time()
    _item(directory, f"vibevoice_a_{HEX}", mtime=now - 10_000)
    _item(directory, f"qwentts_b_{HEX}", mtime=now - 10_000)

    plan = plan_directory(directory, cutoff=now - 3600)
    assert plan.would_empty
    with pytest.raises(SystemExit):
        main([str(directory)])
    # Nothing was deleted.
    assert sorted(p.name for p in directory.iterdir()) == [
        f"qwentts_b_{HEX}.meta",
        f"qwentts_b_{HEX}.wav",
        f"vibevoice_a_{HEX}.meta",
        f"vibevoice_a_{HEX}.wav",
    ]


def test_one_blocking_directory_aborts_all(tmp_path):
    ok = tmp_path / "ok"
    ok.mkdir()
    block = tmp_path / "block"
    block.mkdir()
    now = time.time()
    _item(ok, f"vibevoice_a_{HEX}", mtime=now - 10_000)  # stale
    _item(ok, f"qwentts_b_{HEX}", mtime=now - 10)  # fresh
    _item(block, f"vibevoice_c_{HEX}", mtime=now - 10_000)  # the only (stale) item

    with pytest.raises(SystemExit):
        main([str(ok), str(block)])

    # The safe directory is left untouched because one directory would empty.
    assert (ok / f"vibevoice_a_{HEX}.wav").exists()
    assert (ok / f"qwentts_b_{HEX}.wav").exists()


def test_empty_directory_is_a_noop(tmp_path):
    directory = tmp_path / "cache"
    directory.mkdir()
    main([str(directory)])  # must not raise


def test_missing_directory_errors(tmp_path):
    with pytest.raises(SystemExit):
        main([str(tmp_path / "does-not-exist")])


def test_age_flag_controls_cutoff(tmp_path):
    directory = tmp_path / "cache"
    directory.mkdir()
    now = time.time()
    aged = _item(directory, f"vibevoice_aged_{HEX}", mtime=now - 5000)  # ~1.4 h old
    fresh = _item(directory, f"qwentts_fresh_{HEX}", mtime=now - 100)

    main([str(directory), "--age", "1h"])

    assert all(not p.exists() for p in aged)
    assert all(p.exists() for p in fresh)
