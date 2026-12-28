"""検証の結果の器。

検査そのものは持たない（`checks*.py` が持つ）。分けてあるのは、検査モジュールが
互いを import せずにこの器だけを共有できるようにするため。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from .rows import Mode, PpiRow, SmallMoleculeRow, SnapshotRow

Severity = Literal["error", "warning"]


@dataclass(frozen=True)
class Issue:
    """検証で見つかった1件。構造化エラーの locus と同じ形で出る。

    `hint` は必須。「次に何をすればよいか」を書けない指摘は AI エージェントにとって
    使えない（ankyra の規約）。
    """

    code: str
    message: str
    hint: str
    severity: Severity = "error"
    #: CSV の行番号（1 始まり、ヘッダを 1 行目とする）。ファイル全体の問題なら None。
    row: int | None = None
    column: str | None = None
    row_id: str | None = None

    def __post_init__(self) -> None:
        if not self.hint.strip():
            raise ValueError(f"hint は必須（code={self.code!r}）: 対処法を1文で書くこと")

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "code": self.code,
            "message": self.message,
            "hint": self.hint,
            "severity": self.severity,
        }
        locus: dict[str, Any] = {}
        if self.row is not None:
            locus["row"] = self.row
        if self.column is not None:
            locus["column"] = self.column
        if self.row_id is not None:
            locus["id"] = self.row_id
        if locus:
            payload["locus"] = locus
        return payload


@dataclass
class ValidationReport:
    """検証の結果。`kagigata validate` がこれをそのまま出す。"""

    mode: Mode
    path: Path
    n_rows: int = 0
    issues: list[Issue] = field(default_factory=list)
    rows: list[SmallMoleculeRow | PpiRow | SnapshotRow] = field(default_factory=list)
    strict: bool = False

    @property
    def errors(self) -> list[Issue]:
        return [issue for issue in self.issues if issue.severity == "error"]

    @property
    def warnings(self) -> list[Issue]:
        return [issue for issue in self.issues if issue.severity == "warning"]

    @property
    def ok(self) -> bool:
        """通ったか。`strict` のときは警告も失敗にする。"""
        if self.errors:
            return False
        return not (self.strict and self.warnings)

    def add(self, issue: Issue) -> None:
        self.issues.append(issue)

    def to_payload(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "input": str(self.path),
            "n_rows": self.n_rows,
            "n_valid": len(self.rows),
            "n_errors": len(self.errors),
            "n_warnings": len(self.warnings),
            "valid": self.ok,
            "issues": [issue.to_payload() for issue in self.issues],
            "ids": [row.row_id for row in self.rows],
        }


__all__ = ["Issue", "Severity", "ValidationReport"]
