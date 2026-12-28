"""途中で落ちても出力が壊れない書き込み。

ankyra の `src/ankyra/io/atomic.py`（Apache-2.0, ytworks）から取り込み、
JSON の原子的書き込みを足したもの。

一時ファイルに書いてから ``os.replace`` で差し替える。``os.replace`` は同一
ファイルシステム内では原子的なので、読み手が中途半端な内容を見ることがない。
一時ファイルは必ず**出力先と同じディレクトリ**に作る（別のファイルシステムに
作ると ``os.replace`` が原子的でなくなる）。

本プロダクトでこれが必須である理由は、ディスクを他の4ユーザと共有していて、
書き込み中に空きが尽き得ることにある。半端な成果物が残り、再開がそれを完成品と
誤認するのが最悪の失敗モードなので、`manifest.json` と `job.json` の更新は
必ずこの経路を通す。

**権限に注意が要る。** ``tempfile`` が作るファイルは 0600（所有者だけが読める）
なので、そのまま差し替えると出力が他の利用者から読めなくなる。Docker で ``/work``
をマウントして結果を受け取る使い方では困るため、差し替える前に権限を直す:

- 出力先が既にあれば、その権限を引き継ぐ（上書きで権限が変わらないようにする）
- 無ければ ``0644`` から umask を引いた値にする（通常のファイル作成と同じ）
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Any, Final

#: 出力先が存在しないときに使う権限の素。umask を引いて使う。
_DEFAULT_FILE_MODE: Final[int] = 0o644


def _current_umask() -> int:
    """現在の umask を読む。

    ``os.umask`` は設定しか出来ないので、一度設定して元に戻す。
    """
    current = os.umask(0o022)
    os.umask(current)
    return current


def _mode_for(target: Path) -> int:
    """差し替え後のファイルに付ける権限。"""
    try:
        return stat.S_IMODE(target.stat().st_mode)
    except OSError:
        return _DEFAULT_FILE_MODE & ~_current_umask()


@contextmanager
def atomic_write(
    path: str | Path, *, encoding: str = "utf-8", newline: str = ""
) -> Iterator[IO[str]]:
    """テキストを原子的に書く。

    ``with atomic_write(path) as handle: handle.write(...)`` の形で使う。
    例外が出たら差し替えを行わず、既存のファイルはそのまま残る。
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    mode = _mode_for(target)
    descriptor, temp_name = tempfile.mkstemp(
        dir=target.parent, prefix=f".{target.name}.", suffix=".tmp"
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(descriptor, "w", encoding=encoding, newline=newline) as handle:
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temp_path, mode)
        os.replace(temp_path, target)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise


def atomic_write_bytes(path: str | Path, data: bytes) -> None:
    """バイト列を原子的に書く。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    mode = _mode_for(target)
    descriptor, temp_name = tempfile.mkstemp(
        dir=target.parent, prefix=f".{target.name}.", suffix=".tmp"
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temp_path, mode)
        os.replace(temp_path, target)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise


def atomic_write_json(path: str | Path, payload: dict[str, Any]) -> None:
    """JSON を原子的に書く。`manifest.json` と `job.json` の更新経路。

    `sort_keys=True` にしているのは、同じ内容なら同じバイト列になるようにして、
    差分と sha256 が意味を持つようにするため。
    """
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    with atomic_write(path) as handle:
        handle.write(text)


def quarantine_attempt(job_dir: str | Path) -> Path | None:
    """ジョブディレクトリの軌道とチェックポイントを `previous.<n>/` へ退避する。

    **消さない。** 強制再計算のときと、**進捗があるのに再開点が無いとき**に
    呼ぶ。消さずに移すのは「何が起きたか後から追えるようにする」ため
    （旧軌道に新しい来歴が付いた、という事故を検出できる形で残す）。

    **最下層に置いてある。** `stages/md.py`（投入時の判定）と
    `runner/jobs.py`（強制再計算）の両方が使うので、どちらの層にも
    置けない（`stages/*` は `runner` を import しない規約。CLAUDE.md）。

    返すのは退避先。移すものが無ければ `None`。
    """
    directory = Path(job_dir)
    movable = sorted(directory.glob("traj.*.xtc")) + [
        path
        for name in (
            "state.xml.gz",
            "state.previous.xml.gz",
            "reduced.xtc",
            "decimation.json",
            "md_result.json",
            "checkpoint.chk",
            ".traj.000.xtc_offsets.npz",
            # **部分集合のトポロジと対応表も一緒に退避する。**
            #
            # レビュー指摘 [P1]: 軌道だけを退避していたので、同じ出力先で
            # 別の原子集合で再計算すると、**XTC と対応表は
            # 642 原子、PDB は 325 原子**のままになった。ジョブは `done` だが
            # 解析は mdtraj のトポロジ不一致で落ちる。選択が変わるなら
            # 3 つとも新しい選択から作り直す。
            "subset_topology.pdb",
            "subset_atoms.json",
        )
        if (path := directory / name).exists()
    ]
    if not movable:
        return None
    index = 0
    while (destination := directory / f"previous.{index}").exists():
        index += 1
    destination.mkdir(parents=True, exist_ok=True)
    for path in movable:
        path.rename(destination / path.name)
    return destination


def read_json(path: str | Path) -> dict[str, Any]:
    """JSON を読む。中身が dict でなければ呼び出し側の前提が崩れているので例外。"""
    with Path(path).open(encoding="utf-8") as handle:
        loaded = json.load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"{path} の中身が JSON オブジェクトではない")
    return loaded


def free_disk_gb(path: str | Path) -> float:
    """`path` を含むファイルシステムの空き容量（GB）。

    MD ジョブを投入する前の検査に使う。共有ファイルシステムなので、run の開始時
    ではなく**各ジョブの直前**に呼ぶ必要がある。
    """
    usage = os.statvfs(Path(path))
    return usage.f_bavail * usage.f_frsize / (1024**3)


def sha256_of(path: str | Path) -> str:
    """ファイルの sha256。入力が差し替わったことを検出するために使う。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


__all__ = [
    "atomic_write",
    "atomic_write_bytes",
    "atomic_write_json",
    "free_disk_gb",
    "quarantine_attempt",
    "read_json",
    "sha256_of",
]
