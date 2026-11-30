"""進行の記録と、再開の判定。

**ここが Snakemake を使わない理由そのもの。** 再開の判定を mtime ではなく
「そのステージを作ったときの設定」の内容比較で行い、**違っていたらどの設定が違うかを
名指しで報告する**。「`md.ns` を 20 から 50 に変えました」という対処可能なメッセージに
なるかどうかが、利用者（と AI エージェント）にとっての差になる。mtime 駆動だと、
設定ファイルに触っただけで全部やり直すか、何も起きないかのどちらかになる。

書き込みは必ずアトミック（`files.atomic_write_json`）。ディスクを4ユーザと共有していて
書き込み中に空きが尽き得るので、半端なマニフェストが残って再開がそれを信じるのが
最悪の失敗モードになる。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from .. import __version__
from ..config.schema import Config
from ..files import atomic_write_json, read_json
from ..inputs.rows import Mode
from .dag import STAGES, downstream_of


class StageState(StrEnum):
    """ステージの状態。"""

    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    #: 中断された。チェックポイントは取れており、同じコマンドで続けられる。
    INTERRUPTED = "interrupted"


@dataclass
class StageRecord:
    """1つのステージの記録。"""

    name: str
    state: StageState = StageState.PENDING
    #: このステージを作ったときの設定（依存ブロックだけ）。再開判定の鍵。
    made_from: dict[str, Any] = field(default_factory=dict)
    #: 出力の相対パスと sha256。
    outputs: dict[str, str] = field(default_factory=dict)
    started_at: float | None = None
    finished_at: float | None = None
    attempts: int = 0
    reason: str = ""

    @property
    def seconds(self) -> float | None:
        if self.started_at is None or self.finished_at is None:
            return None
        return round(self.finished_at - self.started_at, 3)

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.name,
            "state": str(self.state),
            "made_from": self.made_from,
            "outputs": self.outputs,
            "attempts": self.attempts,
        }
        for key, value in (
            ("started_at", self.started_at),
            ("finished_at", self.finished_at),
            ("seconds", self.seconds),
        ):
            if value is not None:
                payload[key] = value
        if self.reason:
            payload["reason"] = self.reason
        return payload

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> StageRecord:
        return cls(
            name=str(payload["name"]),
            state=StageState(payload.get("state", "pending")),
            made_from=dict(payload.get("made_from") or {}),
            outputs=dict(payload.get("outputs") or {}),
            started_at=payload.get("started_at"),
            finished_at=payload.get("finished_at"),
            attempts=int(payload.get("attempts", 0)),
            reason=str(payload.get("reason", "")),
        )


def settings_for(stage_name: str, config: Config) -> dict[str, Any]:
    """そのステージの出力を左右する設定だけを取り出す。

    **`resources` はどのステージの依存にも入らない**（`dag.py`）。使う GPU を変えても
    結果は無効にならないので、同じ計算を別のカードで走らせただけで全部やり直すのを
    避けられる。
    """
    stage = STAGES[stage_name]
    dumped = config.dump()
    return {block: dumped[block] for block in stage.config_blocks if block in dumped}


def settings_differences(
    before: dict[str, Any], after: dict[str, Any], prefix: str = ""
) -> list[str]:
    """2つの設定の違いを `md.ns: 20.0 -> 50.0` の形で列挙する。

    **名指しで報告できることがこの関数の存在理由。** 「設定が変わりました」では
    利用者も AI エージェントも次の手を決められない。
    """
    differences: list[str] = []
    for key in sorted(set(before) | set(after)):
        path = f"{prefix}{key}"
        old = before.get(key)
        new = after.get(key)
        if isinstance(old, dict) and isinstance(new, dict):
            differences.extend(settings_differences(old, new, f"{path}."))
        elif old != new:
            if key not in before:
                differences.append(f"{path}: （無し）-> {new!r}")
            elif key not in after:
                differences.append(f"{path}: {old!r} -> （無し）")
            else:
                differences.append(f"{path}: {old!r} -> {new!r}")
    return differences


@dataclass
class Manifest:
    """run 全体の記録。`manifest.json` に入る。"""

    mode: Mode
    input_path: str
    config: dict[str, Any]
    #: 入力ファイルの sha256。入力が差し替わったことを検出できるようにする。
    input_sha256: str = ""
    kagigata_version: str = __version__
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    seed: int = 0
    #: ジョブごとに導出した種。**全て記録する**（種無しの RNG をどこにも置かない）。
    derived_seeds: dict[str, int] = field(default_factory=dict)
    #: GPU プール。**UUID で記録する** — インデックスはコンテナ境界で意味が変わる。
    gpu_uuids: list[str] = field(default_factory=list)
    #: 他ジョブの GPU を意図して共有したか。したなら残す。
    allowed_busy_gpus: bool = False
    stages: dict[str, StageRecord] = field(default_factory=dict)
    row_ids: list[str] = field(default_factory=list)

    FILENAME = "manifest.json"

    # -- 読み書き ---------------------------------------------------------
    def to_payload(self) -> dict[str, Any]:
        return {
            "kagigata_version": self.kagigata_version,
            "mode": self.mode,
            "input": self.input_path,
            "input_sha256": self.input_sha256,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "seed": self.seed,
            "derived_seeds": self.derived_seeds,
            "gpu_uuids": self.gpu_uuids,
            "allowed_busy_gpus": self.allowed_busy_gpus,
            "row_ids": self.row_ids,
            "config": self.config,
            "stages": {name: record.to_payload() for name, record in self.stages.items()},
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> Manifest:
        manifest = cls(
            mode=payload["mode"],
            input_path=str(payload.get("input", "")),
            config=dict(payload.get("config") or {}),
            input_sha256=str(payload.get("input_sha256", "")),
            kagigata_version=str(payload.get("kagigata_version", "")),
            created_at=float(payload.get("created_at", time.time())),
            updated_at=float(payload.get("updated_at", time.time())),
            seed=int(payload.get("seed", 0)),
            derived_seeds=dict(payload.get("derived_seeds") or {}),
            gpu_uuids=list(payload.get("gpu_uuids") or []),
            allowed_busy_gpus=bool(payload.get("allowed_busy_gpus", False)),
            row_ids=list(payload.get("row_ids") or []),
        )
        manifest.stages = {
            name: StageRecord.from_payload(record)
            for name, record in (payload.get("stages") or {}).items()
        }
        return manifest

    @classmethod
    def for_run(
        cls,
        *,
        mode: Mode,
        input_path: str | Path,
        config: dict[str, Any],
        seed: int = 0,
        derived_seeds: dict[str, int] | None = None,
        gpu_uuids: list[str] | None = None,
        allowed_busy_gpus: bool = False,
        row_ids: list[str] | None = None,
    ) -> Manifest:
        """これから走る run のマニフェストを作る。既にあれば作成時刻を引き継ぐ。

        **入力の sha256 を入れる。** パスが同じでも中身が差し替わったことを
        検出できるようにするため（`input_path` の比較だけでは、同じ名前のまま
        別の内容になった CSV を見逃す）。
        """
        from ..files import sha256_of

        path = Path(input_path)
        digest = ""
        try:
            digest = sha256_of(path)
        except OSError:  # pragma: no cover - 入力は検証済みなので通常来ない
            digest = ""
        return cls(
            mode=mode,
            input_path=str(path.resolve()),
            config=config,
            input_sha256=digest,
            seed=seed,
            derived_seeds=dict(derived_seeds or {}),
            gpu_uuids=list(gpu_uuids or []),
            allowed_busy_gpus=allowed_busy_gpus,
            row_ids=list(row_ids or []),
        )

    def save(self, directory: str | Path) -> Path:
        """アトミックに書く。中途半端なマニフェストを残さない。"""
        self.updated_at = time.time()
        path = Path(directory) / self.FILENAME
        atomic_write_json(path, self.to_payload())
        return path

    @classmethod
    def load(cls, directory: str | Path) -> Manifest | None:
        path = Path(directory) / cls.FILENAME
        if not path.exists():
            return None
        return cls.from_payload(read_json(path))

    # -- ステージの出入り -------------------------------------------------
    def record(self, name: str) -> StageRecord:
        if name not in self.stages:
            self.stages[name] = StageRecord(name=name)
        return self.stages[name]

    def begin(self, name: str, config: Config) -> StageRecord:
        record = self.record(name)
        record.state = StageState.RUNNING
        record.started_at = time.time()
        record.finished_at = None
        record.attempts += 1
        record.made_from = settings_for(name, config)
        return record

    def finish(self, name: str, outputs: dict[str, str] | None = None) -> StageRecord:
        record = self.record(name)
        record.state = StageState.DONE
        record.finished_at = time.time()
        if outputs:
            record.outputs = outputs
        record.reason = ""
        return record

    def fail(self, name: str, reason: str) -> StageRecord:
        record = self.record(name)
        record.state = StageState.FAILED
        record.finished_at = time.time()
        record.reason = reason
        return record

    # -- 再開の判定 -------------------------------------------------------
    def can_skip(self, name: str, config: Config) -> tuple[bool, list[str]]:
        """そのステージを飛ばせるか。飛ばせないなら理由（設定の違い）を返す。

        飛ばせるのは「`done` かつ `made_from` が現在の設定と一致する」ときだけ。
        mtime は見ない。
        """
        record = self.stages.get(name)
        if record is None or record.state != StageState.DONE:
            return False, []
        wanted = settings_for(name, config)
        differences = settings_differences(record.made_from, wanted)
        return (not differences), differences

    def invalidate_downstream(self, name: str, mode: Mode, reason: str) -> list[str]:
        """そのステージと、**その下流だけ**を未実行に戻す。

        上流をやり直さないのが肝で、MD をやり直さずに順位付けだけ変えられるのは
        これがあるから。
        """
        touched: list[str] = []
        for stage_name in (name, *downstream_of(mode, name)):
            record = self.stages.get(stage_name)
            if record is None or record.state == StageState.PENDING:
                continue
            record.state = StageState.PENDING
            record.outputs = {}
            record.reason = reason
            record.finished_at = None
            touched.append(stage_name)
        return touched

    def progress(self, mode: Mode) -> list[dict[str, Any]]:
        """`status` が出すステージ別の進行。"""
        from .dag import stages_for

        rows: list[dict[str, Any]] = []
        for stage in stages_for(mode):
            record = self.stages.get(stage.name)
            rows.append(
                {
                    "name": stage.name,
                    "description": stage.description,
                    "state": str(record.state) if record else str(StageState.PENDING),
                    "seconds": record.seconds if record else None,
                    "attempts": record.attempts if record else 0,
                    "reason": record.reason if record else "",
                }
            )
        return rows


__all__ = [
    "Manifest",
    "StageRecord",
    "StageState",
    "settings_differences",
    "settings_for",
]
