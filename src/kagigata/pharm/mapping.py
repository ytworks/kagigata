"""相互作用 → リガンド側ファーマコフォアの対応表。

**この表を取り違えると、出力の化学的な意味が反転する。** ProLIF の命名は
リガンド側の視点であることを実測で確認済み（`tests/unit/test_prolif_conventions.py`）:
`HBDonor` はリガンドがドナー、`HBAcceptor` はリガンドがアクセプタ。

種の名前は **RDKit の feature family 名**にする。独自の HBD/HBA にすると、対になる
kagiana の `pharm3d --pharmacophore` に渡らなくなる。

点の取り方も表に持つ。`HBDonor` はリガンド側に (ドナー重原子, その水素) の2原子が
返るので、**重心ではなく重原子**を使う（重心は水素側へ 0.3 Å 超ずれる。実測済み）。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Final


class PointRule(StrEnum):
    """リガンド側の原子群から点を作る規則。"""

    HEAVY_ATOM = "heavy_atom"
    """参加原子のうち重原子（水素でないもの）の位置。1 つに決まる。

    `HBDonor` で (N, H) が返るときに水素を混ぜないための規則。"""

    RING_CENTROID = "ring_centroid"
    """環原子の重心。`PiStacking` などで返るのは環の全原子。"""

    GROUP_CENTROID = "group_centroid"
    """参加重原子の重心。カルボキシラートやグアニジニウムのような荷電基。

    **片方の酸素を使ってはいけない** — 対称等価な原子のどちらが返るかは
    フレームごとに変わり得るので、位置が飛ぶ。"""

    FEATURE_CENTROID = "feature_centroid"
    """その原子が属する RDKit フィーチャ全体の重心。疎水接触で使う。

    接触した1原子だけを使うと、同じ疎水基の別の原子が接触したフレームで
    点が飛ぶ。"""


class DirectionKind(StrEnum):
    """方向の種類。**平均の取り方が違う。**"""

    POLAR = "polar"
    """向きが定まるベクトル（H 結合の供与方向など）。普通のベクトル平均でよい。"""

    AXIAL = "axial"
    """符号に意味が無い軸（芳香環の法線）。**単純なベクトル平均をしてはいけない** —
    裏返る環が打ち消し合ってゼロになる。配向テンソルの主軸を取る。"""

    NONE = "none"
    """方向が定義できない（疎水接触、荷電基の重心）。"""


@dataclass(frozen=True)
class InteractionMapping:
    """1 つの相互作用の扱い方。"""

    #: ProLIF のクラス名。
    interaction: str
    #: リガンドが提供するもの。RDKit の feature family 名。
    pharmacophore_type: str
    #: 点の取り方。
    point_rule: PointRule
    #: 方向の種類。
    direction: DirectionKind
    #: どちら側が供与するか。出力列 `interaction_direction`。
    role: str
    #: 角度の指標を持つか（`mean_angle_deg` が埋まるか）。
    has_angle: bool = False
    #: 下位種（`PiStacking` の分解など）。
    subtype: str = ""
    #: 補足。出力の `notes` や schema に載る。
    note: str = ""


#: **唯一の対応表。** ここに無い相互作用は採用しない。
MAPPINGS: Final[tuple[InteractionMapping, ...]] = (
    InteractionMapping(
        "HBDonor",
        "Donor",
        PointRule.HEAVY_ATOM,
        DirectionKind.POLAR,
        role="ligand_donates",
        has_angle=True,
        note="リガンド側に (ドナー重原子, その水素) の2原子が返る。点は重原子",
    ),
    InteractionMapping(
        "HBAcceptor",
        "Acceptor",
        PointRule.HEAVY_ATOM,
        DirectionKind.POLAR,
        role="ligand_accepts",
        has_angle=True,
    ),
    InteractionMapping(
        "Hydrophobic",
        "Hydrophobe",
        PointRule.FEATURE_CENTROID,
        DirectionKind.NONE,
        role="mutual",
    ),
    InteractionMapping(
        "PiStacking",
        "Aromatic",
        PointRule.RING_CENTROID,
        DirectionKind.AXIAL,
        role="mutual",
        note="ProLIF の既定では FaceToFace と EdgeToFace の合成。下位種を別に出す",
    ),
    InteractionMapping(
        "FaceToFace",
        "Aromatic",
        PointRule.RING_CENTROID,
        DirectionKind.AXIAL,
        role="mutual",
        has_angle=True,
        subtype="FaceToFace",
        note="環を平行に重ねる。EdgeToFace とは環の置き方が違うので潰さない",
    ),
    InteractionMapping(
        "EdgeToFace",
        "Aromatic",
        PointRule.RING_CENTROID,
        DirectionKind.AXIAL,
        role="mutual",
        has_angle=True,
        subtype="EdgeToFace",
        note="環を T 字に置く。FaceToFace とは環の置き方が違うので潰さない",
    ),
    InteractionMapping(
        "Cationic",
        "PosIonizable",
        PointRule.GROUP_CENTROID,
        DirectionKind.NONE,
        role="ligand_cation",
    ),
    InteractionMapping(
        "Anionic",
        "NegIonizable",
        PointRule.GROUP_CENTROID,
        DirectionKind.NONE,
        role="ligand_anion",
    ),
    InteractionMapping(
        "CationPi",
        "PosIonizable",
        PointRule.GROUP_CENTROID,
        DirectionKind.NONE,
        role="ligand_cation",
        has_angle=True,
        note="リガンドが陽イオン、タンパク質側が環",
    ),
    InteractionMapping(
        "PiCation",
        "Aromatic",
        PointRule.RING_CENTROID,
        DirectionKind.AXIAL,
        role="ligand_ring",
        has_angle=True,
        note="リガンドが環、タンパク質側が陽イオン",
    ),
    InteractionMapping(
        "XBDonor",
        "Hydrophobe",
        PointRule.HEAVY_ATOM,
        DirectionKind.POLAR,
        role="ligand_halogen",
        has_angle=True,
        note="ハロゲン結合。RDKit の fdef にハロゲン族が無いので Hydrophobe に寄せ、"
        "notes で明示する。kagiana に渡すときもこの扱い",
    ),
    InteractionMapping(
        "XBAcceptor",
        "Acceptor",
        PointRule.HEAVY_ATOM,
        DirectionKind.POLAR,
        role="ligand_accepts_halogen",
        has_angle=True,
    ),
    InteractionMapping(
        "MetalDonor",
        "ZnBinder",
        PointRule.GROUP_CENTROID,
        DirectionKind.NONE,
        role="ligand_chelates",
    ),
    InteractionMapping(
        "MetalAcceptor",
        "ZnBinder",
        PointRule.GROUP_CENTROID,
        DirectionKind.NONE,
        role="ligand_chelated",
    ),
)

#: 名前で引く。
BY_INTERACTION: Final[dict[str, InteractionMapping]] = {
    mapping.interaction: mapping for mapping in MAPPINGS
}

#: **採用しない相互作用とその理由。** 黙って落とすのではなく理由を持つ。
EXCLUDED: Final[dict[str, str]] = {
    "VdWContact": ("ほぼ常に成立し、ファーマコフォアの種を持たないキーが数百出て順位付けを埋める"),
    "WaterBridge": (
        "既定オフ。水を保存する必要があり、軌道のディスクが約 10 倍になる。有効時は別ファイルに出す"
    ),
    "ImplicitHBDonor": "水素を明示した軌道を使うので要らない",
    "ImplicitHBAcceptor": "水素を明示した軌道を使うので要らない",
}


def mapping_for(interaction: str) -> InteractionMapping:
    """相互作用の扱い方を引く。採用していないものは理由付きで拒否する。"""
    found = BY_INTERACTION.get(interaction)
    if found is not None:
        return found
    if interaction in EXCLUDED:
        raise KeyError(f"{interaction} は採用していない: {EXCLUDED[interaction]}")
    raise KeyError(
        f"{interaction} は対応表に無い。ProLIF が新しい相互作用を追加した可能性がある。"
        "pharm/mapping.py の MAPPINGS に足すか、EXCLUDED に理由付きで入れること"
    )


#: PPI でリガンド側がタンパク質のときの、残基 → 官能基とファーマコフォア種。
#: どの残基を模倣すべきかが分かるので、設計上の価値がある。
RESIDUE_GROUPS: Final[dict[str, tuple[str, str]]] = {
    "ARG": ("guanidinium", "PosIonizable"),
    "LYS": ("ammonium", "PosIonizable"),
    "HIS": ("imidazole", "Aromatic"),
    "ASP": ("carboxylate", "NegIonizable"),
    "GLU": ("carboxylate", "NegIonizable"),
    "SER": ("hydroxyl", "Donor"),
    "THR": ("hydroxyl", "Donor"),
    "TYR": ("phenol", "Aromatic"),
    "TRP": ("indole", "Aromatic"),
    "PHE": ("phenyl", "Aromatic"),
    "ASN": ("amide", "Donor"),
    "GLN": ("amide", "Donor"),
    "CYS": ("thiol", "Donor"),
    "MET": ("thioether", "Hydrophobe"),
    "LEU": ("isobutyl", "Hydrophobe"),
    "ILE": ("sec-butyl", "Hydrophobe"),
    "VAL": ("isopropyl", "Hydrophobe"),
    "ALA": ("methyl", "Hydrophobe"),
    "PRO": ("pyrrolidine", "Hydrophobe"),
    "GLY": ("backbone", "Hydrophobe"),
}


def residue_group(resname: str) -> tuple[str, str]:
    """PPI のリガンド側残基から (官能基, ファーマコフォア種) を引く。

    知らない残基（非標準残基、修飾残基）は空の官能基と `Hydrophobe` にする。
    推測で種を決めると、出力の意味が静かに狂う。
    """
    return RESIDUE_GROUPS.get(resname.strip().upper(), ("", "Hydrophobe"))


__all__ = [
    "BY_INTERACTION",
    "EXCLUDED",
    "MAPPINGS",
    "RESIDUE_GROUPS",
    "DirectionKind",
    "InteractionMapping",
    "PointRule",
    "mapping_for",
    "residue_group",
]
