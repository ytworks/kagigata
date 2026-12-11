"""頭部と尾部の接合型。

2つのユースケースは**頭部だけが違い、尾部を共有する**。接合が綺麗になるのは、
両頭部が `list[PoseSpec]` を出し、**下流がどちらが走ったか知らない**から:

    A:  prep_receptor → prep_ligand → dock → select_poses ─┐
                                                            ├→ build_systems → md
    B:  prep_complex → split_chains → single_pose ─────────┘    → fingerprint → rank

`LigandSpec` が初日から「鎖」と「低分子」の両方を扱うのが要点である。PPI 固有の
リスク（リガンドがポリマーで、ProLIF の分子構築が複雑）を型の段階で封じ込める。

パッケージ直下に置くのは層の都合で、`stages/*` も `runner/*` もここを**下向きに**
import する（`stages/*` は互いを import しない規約。CLAUDE.md）。
"""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

LigandKind = Literal["small_molecule", "chain"]

#: 低分子の配位子を置く鎖 ID。**受容体と衝突しない値にする。**
#:
#: 解析は鎖で分子を切り出すので（`analysis/molecules.py`）、受容体のどれかと同じだと
#: 配位子が受容体に混ざる。したがって入力 PDB にこの鎖 ID が既にあったら、頭部が
#: 配位子を足す前に**入力検証が拒否する**。
#:
#: **ここに在るのは層の都合である。** 頭部（`prep`）が足し、解析が切り出し、
#: 入力検証が衝突を見るので、`inputs` から `prep` を import できない層の順序の下で
#: 3 者が共有できる置き場はここだけ（`specs.py` は層の表に無い接合型）。
LIGAND_CHAIN_ID = "X"

#: 低分子の配位子の残基名。組み立てた系から配位子の原子を引くのに使う。
LIGAND_RESNAME = "LIG"


@dataclass(frozen=True)
class LigandSpec:
    """ファーマコフォアを求める対象。低分子でも、タンパク質鎖でもよい。"""

    kind: LigandKind
    #: 低分子のとき: 3D 配座の SDF。
    sdf: Path | None = None
    #: 鎖のとき（PPI）: リガンドとして見る鎖。
    chains: tuple[str, ...] = ()
    #: 低分子のとき: 形式電荷。**仮定であって結果ではない**ので記録する。
    net_charge: int | None = None
    #: 低分子のとき: 与えられた SMILES（プロトン化状態はこれが決める）。
    smiles: str = ""
    #: 鎖のとき（PPI）: **設計対象をペプチド断片に限る**残基範囲（両端を含む）。
    #: MD は鎖全体を流し、ここで絞るのは出力だけ（`stages/analyze.py` に理由）。
    resid_range: tuple[int, int] | None = None

    @property
    def is_protein(self) -> bool:
        return self.kind == "chain"

    def to_payload(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "sdf": str(self.sdf) if self.sdf else None,
            "chains": list(self.chains),
            "net_charge": self.net_charge,
            "smiles": self.smiles,
            "resid_range": list(self.resid_range) if self.resid_range else None,
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> LigandSpec:
        sdf = payload.get("sdf")
        # **残基範囲は往復させる。** `analyze --reanalyze` は `pose.json` だけから
        # 復元するので、ここで落とすと**再解析では範囲外の残基が戻ってくる**。
        resid_range = payload.get("resid_range") or None
        return cls(
            kind=payload["kind"],
            sdf=Path(sdf) if sdf else None,
            chains=tuple(payload.get("chains") or ()),
            net_charge=payload.get("net_charge"),
            smiles=str(payload.get("smiles", "")),
            resid_range=(int(resid_range[0]), int(resid_range[1])) if resid_range else None,
        )


@dataclass(frozen=True)
class PoseSpec:
    """1 つの MD 仮説。

    経路 A は上位 N 個、経路 B は**厳密に 1 個**を出す（ポーズが 1 種類しかない）。
    """

    row_id: str
    #: 経路 B は常に 0。
    pose_index: int
    #: 受容体側の鎖。
    receptor_chains: tuple[str, ...]
    ligand: LigandSpec
    #: 組み立てた系を置いたディレクトリ（`prep/store.py`）。レプリカで共有する。
    system_dir: Path
    #: 入力 PDB との原子対応を置いたディレクトリ（`frame/inputframe.py`）。
    #: ふつう `system_dir` と同じ。出力座標が入力 PDB の座標系になる根拠。
    frame_dir: Path
    #: ドッキングのスコアと順位、または `{"source": "input_complex"}`。
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def ligand_chains(self) -> tuple[str, ...]:
        return self.ligand.chains

    def to_payload(self) -> dict[str, Any]:
        return {
            "row_id": self.row_id,
            "pose_index": self.pose_index,
            "receptor_chains": list(self.receptor_chains),
            "ligand": self.ligand.to_payload(),
            "system_dir": str(self.system_dir),
            "frame_dir": str(self.frame_dir),
            "provenance": self.provenance,
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> PoseSpec:
        """`pose.json` から戻す。**`analyze` が結合モードを復元する入口。**

        残しておかないと、解析のやり直しがドッキングのやり直しから始まる
        （どの鎖がリガンドか、SDF がどれか、ドッキングのスコアが何だったかは
        推測では復元できない）。
        """
        provenance = dict(payload.get("provenance") or {})
        ligand = LigandSpec.from_payload(payload["ligand"])
        # **旧形式の読み戻し。** レビュー指摘 [P1]: 残基範囲を
        # `ligand.resid_range` に持つようにする前の `pose.json` は、
        # `provenance.ligand_resid_range` にしか持っていない。読み戻さないと
        # **再解析で範囲が `None` に戻り、範囲外の残基が設計制約として復活する**。
        if ligand.resid_range is None:
            legacy = provenance.get("ligand_resid_range")
            if legacy and len(legacy) == 2:
                with suppress(TypeError, ValueError):
                    ligand = replace(ligand, resid_range=(int(legacy[0]), int(legacy[1])))
        return cls(
            row_id=str(payload["row_id"]),
            pose_index=int(payload["pose_index"]),
            receptor_chains=tuple(payload.get("receptor_chains") or ()),
            ligand=ligand,
            system_dir=Path(payload["system_dir"]),
            frame_dir=Path(payload["frame_dir"]),
            provenance=provenance,
        )


__all__ = [
    "LIGAND_CHAIN_ID",
    "LIGAND_RESNAME",
    "LigandKind",
    "LigandSpec",
    "PoseSpec",
]
