"""アトミック書き込み。

**ディスク満杯や中断で半端な成果物が残り、再開がそれを完成品と誤認する**のが
本プロダクトで最悪の失敗モードなので、ここは中断点ごとに検査する。
ファイルシステムを4ユーザと共有していて、書き込み中に空きが尽き得る。
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from kagigata.files import (
    atomic_write,
    atomic_write_bytes,
    atomic_write_json,
    free_disk_gb,
    read_json,
)


def test_atomic_write_creates_the_file(tmp_path: Path) -> None:
    target = tmp_path / "out.txt"
    with atomic_write(target) as handle:
        handle.write("できた")
    assert target.read_text(encoding="utf-8") == "できた"


def test_atomic_write_creates_missing_parents(tmp_path: Path) -> None:
    target = tmp_path / "a" / "b" / "out.txt"
    with atomic_write(target) as handle:
        handle.write("x")
    assert target.exists()


def test_failure_leaves_no_file_at_all(tmp_path: Path) -> None:
    """書いている途中で落ちたら、**壊れたファイルではなく無い状態**にする。

    中途半端な成果物が残るほうが危ない。再開がそれを完成品と誤認するため。
    """
    target = tmp_path / "out.txt"
    with pytest.raises(RuntimeError), atomic_write(target) as handle:
        handle.write("途中まで")
        raise RuntimeError("ディスクが尽きた")
    assert not target.exists()
    assert list(tmp_path.iterdir()) == [], "一時ファイルも残さない"


def test_failure_keeps_the_previous_content(tmp_path: Path) -> None:
    """上書きに失敗したら、前の内容がそのまま残る。"""
    target = tmp_path / "out.txt"
    target.write_text("前の内容", encoding="utf-8")
    with pytest.raises(RuntimeError), atomic_write(target) as handle:
        handle.write("新しい内容")
        raise RuntimeError("落ちた")
    assert target.read_text(encoding="utf-8") == "前の内容"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out.txt"]


def test_temp_file_is_created_next_to_the_target(tmp_path: Path) -> None:
    """一時ファイルは出力先と同じディレクトリに作る。

    別のファイルシステムに作ると `os.replace` が原子的でなくなる。
    """
    target = tmp_path / "out.txt"
    seen: list[list[str]] = []
    with atomic_write(target) as handle:
        handle.write("x")
        seen.append([p.name for p in tmp_path.iterdir()])
    assert seen[0], "書いている間、同じディレクトリに一時ファイルがある"
    assert all(name.startswith(".out.txt.") for name in seen[0])


def test_new_file_is_readable_by_others(tmp_path: Path) -> None:
    """tempfile の既定 0600 のままだと、Docker でマウントした出力が読めなくなる。"""
    target = tmp_path / "out.txt"
    with atomic_write(target) as handle:
        handle.write("x")
    mode = stat.S_IMODE(target.stat().st_mode)
    assert mode & stat.S_IRUSR
    # umask 022 の通常環境なら 0644。umask が厳しい環境でも所有者は読める。
    assert mode != 0o600 or (0o022 & os.umask(0o022)) != 0o022


def test_overwrite_keeps_the_existing_mode(tmp_path: Path) -> None:
    target = tmp_path / "out.txt"
    target.write_text("old", encoding="utf-8")
    target.chmod(0o640)
    with atomic_write(target) as handle:
        handle.write("new")
    assert stat.S_IMODE(target.stat().st_mode) == 0o640


def test_atomic_write_bytes(tmp_path: Path) -> None:
    target = tmp_path / "out.bin"
    atomic_write_bytes(target, b"\x00\x01\x02")
    assert target.read_bytes() == b"\x00\x01\x02"


def test_atomic_write_bytes_leaves_nothing_on_failure(tmp_path: Path) -> None:
    target = tmp_path / "out.bin"
    target.write_bytes(b"old")
    with pytest.raises(TypeError):
        atomic_write_bytes(target, "文字列はバイト列ではない")  # type: ignore[arg-type]
    assert target.read_bytes() == b"old"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out.bin"]


# --------------------------------------------------------------------------
# JSON
# --------------------------------------------------------------------------
def test_json_round_trip(tmp_path: Path) -> None:
    target = tmp_path / "manifest.json"
    payload = {"state": "done", "ns": 20.0, "uuid": "GPU-abc"}
    atomic_write_json(target, payload)
    assert read_json(target) == payload


def test_json_is_written_with_sorted_keys(tmp_path: Path) -> None:
    """同じ内容なら同じバイト列になるようにする。差分と sha256 が意味を持つため。"""
    first = tmp_path / "a.json"
    second = tmp_path / "b.json"
    atomic_write_json(first, {"b": 2, "a": 1})
    atomic_write_json(second, {"a": 1, "b": 2})
    assert first.read_bytes() == second.read_bytes()


def test_json_keeps_japanese_readable(tmp_path: Path) -> None:
    target = tmp_path / "x.json"
    atomic_write_json(target, {"note": "参照座標系が信頼できない"})
    assert "参照座標系" in target.read_text(encoding="utf-8")


def test_read_json_refuses_a_non_object(tmp_path: Path) -> None:
    target = tmp_path / "x.json"
    target.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    with pytest.raises(ValueError, match="JSON オブジェクトではない"):
        read_json(target)


# --------------------------------------------------------------------------
# ディスク
# --------------------------------------------------------------------------
def test_free_disk_gb_is_positive(tmp_path: Path) -> None:
    assert free_disk_gb(tmp_path) > 0


def test_frame_records_are_published_atomically(tmp_path: Path) -> None:
    """**生記録もアトミックに置く。**

    直接書くと、ディスクが尽きたり落ちたりしたときに**途中まで書かれた
    ファイルが残り、`gc --level results` がそれを完成品と誤認して軌道を
    消す** — 計画 §7 が挙げる最悪の失敗モードがこれである。

    書いている途中では、一時ファイルはあるが**目的のパスには何も無い**こと。
    """
    from kagigata.io.frames import FRAME_COLUMNS, write_frames

    target = tmp_path / "frames.parquet"
    rows = [dict.fromkeys(FRAME_COLUMNS) | {"run_id": "r0", "frame": 0, "present": True}]
    written = write_frames(target, rows)
    assert written.exists()
    # 一時ファイルを残さない。
    leftovers = [path.name for path in tmp_path.iterdir() if path.name.startswith(".")]
    assert leftovers == [], f"一時ファイルが残っている: {leftovers}"

    # 既にあるファイルを置き換えるときも、壊れた中間状態を残さない。
    again = write_frames(target, rows * 3)
    assert again.exists()
    from kagigata.io.frames import read_frames

    assert len(read_frames(again)) == 3


def test_quarantine_moves_the_subset_topology_and_the_atom_table(tmp_path: Path) -> None:
    """**退行テスト。軌道だけ退避して、古い部分集合 PDB が残っていた。**

    レビュー指摘 [P1]（9 巡目）: 同じ出力先で `keep_all_solute: true` に
    切り替えて再計算すると、**XTC と対応表は 642 原子・PDB は 325 原子**の
    ままになり、ジョブは `done` なのに解析が mdtraj のトポロジ不一致で落ちた。

    選択が変わるなら 3 つ（軌道・部分集合 PDB・原子対応表）とも新しい選択から
    作り直す必要があるので、退避も 3 つまとめて行う。
    """
    from kagigata.files import quarantine_attempt

    job = tmp_path / "job"
    job.mkdir()
    names = (
        "traj.000.xtc",
        "state.xml.gz",
        "subset_topology.pdb",
        "subset_atoms.json",
    )
    for name in names:
        (job / name).write_text("x", encoding="utf-8")
    # 退避の対象ではないもの（記録とログ）は残ること。
    (job / "job.json").write_text("{}", encoding="utf-8")

    destination = quarantine_attempt(job)
    assert destination is not None
    for name in names:
        assert not (job / name).exists(), f"{name} を退避していない"
        assert (destination / name).exists(), f"{name} が退避先に無い"
    assert (job / "job.json").exists(), "ジョブ記録まで退避している"
