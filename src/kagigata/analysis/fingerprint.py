"""ProLIF による相互作用の検出。

**入力は「重ね合わせ済みの座標」。** 関数が生の軌道ではなくフレームごとの復元座標を
受け取るので、「重ね合わせてから点を拾う」という順序が構造として現れる。順序を逆に
すると出力座標が MD の箱の座標系になり、入力 PDB に重ねられない。

**MDAnalysis の結合次数推測は使わない**（`molecules.py` に理由）。分子は RDKit に
残基テンプレートから作らせ、フレームごとに座標だけ差し替える。

presence と strict の 2 セットのカットオフで 2 回評価する。**両者の占有率の差が
結果のカットオフ感度そのもの**で、それを出すかどうかが「再現可能な解析」と
「誰も記録していない閾値に結論が静かに依存した解析」の分かれ目になる。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..config.schema import PRESENCE_CUTOFFS, STRICT_CUTOFFS, Config
from ..pharm.mapping import BY_INTERACTION
from .molecules import ChainTemplate


@dataclass(frozen=True)
class Observation:
    """1 フレームに観測された 1 つの相互作用。"""

    frame: int
    interaction: str
    protein_chain: str
    protein_resseq: int
    protein_resname: str
    #: **元のトポロジでの**原子番号（部分分子の番号ではない）。
    protein_atoms: tuple[int, ...]
    ligand_atoms: tuple[int, ...]
    ligand_chain: str = ""
    ligand_resseq: int = 0
    ligand_resname: str = ""
    #: 挿入コード（入力 PDB のもの。無ければ空）。
    #:
    #: **グルーピングキーに入る。** レビュー指摘 [P1]: 持っていなかったので
    #: `R:LEU113` と `R:TYR113A` の接触が CSV の 1 行に混ざり、Leu に存在しない
    #: CE2 が Leu の接触として報告された（12 行が 11 行に減り、`CB;CE2` が
    #: 同じ行に入った。表示される残基名は `PYTHONHASHSEED` で変わった）。
    protein_icode: str = ""
    ligand_icode: str = ""
    #: 入力 PDB の残基に**帰属できなかった**か。
    #:
    #: レビュー指摘 [P1]: 対応表の無い旧軌道で復元が「曖昧」として対応を
    #: 外した原子に、部分集合トポロジのラベル（挿入コードなし）をそのまま
    #: 付けていた。実測 — `L:505` が HIS・`L:505A` が LEU の入力で、
    #: 旧形式は 46 原子の曖昧性を警告しながら品質判定 GREEN のまま
    #: `LEU505.L:backbone` を第 3 必須点に出した（入力にその LEU は無い）。
    identity_unresolved: bool = False
    distance: float = float("nan")
    angle: float = float("nan")
    strict: bool = False
    angles: tuple[tuple[str, float], ...] = ()


@dataclass
class FingerprintResult:
    """1 本の軌道の検出結果。"""

    observations: list[Observation] = field(default_factory=list)
    n_frames: int = 0
    parameters: dict[str, Any] = field(default_factory=dict)
    versions: dict[str, str] = field(default_factory=dict)


def interaction_names(config: Config) -> list[str]:
    """使う相互作用。`VdWContact` は入らない（対応表が持つ判断）。

    `WaterBridge` は**ここでは足さない**。レビュー指摘 [P2]: 以前は
    `config.analysis.water_bridge` で名前だけ足していたが、軌道に水が
    保存されていない（`md.keep_*` はリガンドとポケット残基だけ）ので検出は
    1 件も出なかった。名前を足すだけの分岐は「機能がある」ように読めるので
    消し、設定検証側（`config/schema.py`）で `true` を拒否する。
    """
    del config  # 現状どの設定でも相互作用集合は変わらない
    return [name for name in BY_INTERACTION if name in PRESENCE_CUTOFFS]


def _angles_of(interaction: str, metadata: dict[str, Any]) -> tuple[tuple[str, float], ...]:
    """カットオフと同じ名前・順で測定角を返す。先頭が CSV の代表角。

    ProLIF は環の法線を使う角を 0〜90° に畳んで検出する一方、記録には
    0〜180° の生の角を返す。環の原子順で角度の平均や Q_geom が変わらない
    よう、ここで検出と揃える。水素結合とハロゲン結合の角度は向きを保つ。
    """
    ring = interaction in ("FaceToFace", "EdgeToFace", "CationPi", "PiCation")
    found = []
    for key in PRESENCE_CUTOFFS[interaction]:
        if not key.endswith("angle") or metadata.get(key) is None:
            continue
        angle = float(metadata[key])
        if ring and 90.0 < angle <= 180.0:
            angle = 180.0 - angle
        found.append((key, angle))
    return tuple(found)


def _residue_of(identifier: Any) -> tuple[str, int, str]:
    """ProLIF の `ResidueId` から (鎖, 番号, 名前)。"""
    return (
        str(getattr(identifier, "chain", "") or ""),
        int(getattr(identifier, "number", 0) or 0),
        str(getattr(identifier, "name", "") or ""),
    )


def identified_residue(
    identity_of: dict[int, tuple[str, int, str, str, str]] | None,
    atoms: tuple[int, ...],
    fallback: tuple[str, int, str],
) -> tuple[str, int, str, str]:
    """関与原子から**入力 PDB での残基**を決める。(鎖, 番号, 挿入コード, 残基名)。

    `identity_of` が無いか当たらなければ `fallback`（ProLIF のラベル）に倒し、
    挿入コードは空にする。

    **入力 PDB から取るのは、解析が読むトポロジでは同定が壊れているから。**
    レビュー指摘 [P1]: 部分集合トポロジは PDB 経由なので挿入コードが落ち、
    負の残基番号が 9999 になる。`113` と `113A` が混ざり、入力の `-1` が
    出力で `9999` になっていた。

    関与原子のどれから引いても同じ残基なので、**当たった最初の 1 つ**を使う。
    """
    if identity_of:
        found = next((identity_of[index] for index in atoms if index in identity_of), None)
        if found is not None:
            chain, resseq, icode, resname, _name = found
            return str(chain), int(resseq), str(icode), str(resname)
    chain, resseq, resname = fallback
    return str(chain), int(resseq), "", str(resname)


def identity_resolved(
    identity_of: dict[int, tuple[str, int, str, str, str]] | None,
    atoms: tuple[int, ...],
) -> bool:
    """その接触を**入力 PDB の残基に帰属できたか**。

    対応表が無い run（`identity_of` が空）では「帰属できたか」を問えないので
    True に倒す（判定の対象は、対応表があるのに当たらなかった場合）。
    """
    if not identity_of:
        return True
    return any(int(index) in identity_of for index in atoms)


def run_fingerprint(
    ligand: ChainTemplate,
    protein: ChainTemplate,
    frames: dict[int, np.ndarray],
    config: Config,
    *,
    ligand_is_protein: bool = False,
    identity_of: dict[int, tuple[str, int, str, str, str]] | None = None,
) -> FingerprintResult:
    """重ね合わせ済みの座標に ProLIF をかける。

    `frames` はフレーム番号 → **元のトポロジ全原子の復元座標**。

    `identity_of` は**トポロジ原子番号 → 入力 PDB での同定**
    （鎖・符号付き残基番号・挿入コード・残基名・原子名）。渡されたら、
    残基の同定はこちらを使う。

    **渡すのは、解析が読むトポロジでは同定が壊れているから。** レビュー指摘
    [P1]: 部分集合トポロジは PDB 経由なので**挿入コードが落ち、負の残基番号が
    9999 になる**。そこから同定すると `113` と `113A` が混ざり、入力の `-1` が
    出力で `9999` になる。ProLIF の残基ラベルはそのトポロジ由来なので、
    入力 PDB の同定で上書きする。
    """
    import os
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    requested = config.analysis.n_jobs
    available = (
        len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    )
    jobs = min(len(frames), requested or min(4, available, max(1, len(frames) // 256)))
    if jobs > 1:
        # 独立したプロセスに連続区間を割り当て、提出順に回収する。
        # 親の OpenMM コンテキストやネイティブスレッドを継承しない。
        serial = config.model_copy(
            update={"analysis": config.analysis.model_copy(update={"n_jobs": 1})}
        )
        indices = sorted(frames)
        with ProcessPoolExecutor(max_workers=jobs, mp_context=get_context("spawn")) as pool:
            results = [
                pool.submit(
                    run_fingerprint,
                    ligand,
                    protein,
                    {
                        i: frames[i]
                        for i in indices[len(indices) * j // jobs : len(indices) * (j + 1) // jobs]
                    },
                    serial,
                    ligand_is_protein=ligand_is_protein,
                    identity_of=identity_of,
                )
                for j in range(jobs)
            ]
            result = results[0].result()
            for future in results[1:]:
                part = future.result()
                result.observations.extend(part.observations)
                result.n_frames += part.n_frames
        result.parameters["n_jobs"] = jobs
        return result

    import MDAnalysis
    import prolif

    from .molecules import to_prolif

    names = interaction_names(config)
    presence = {name: PRESENCE_CUTOFFS[name] for name in names if name in PRESENCE_CUTOFFS}
    strict = {name: STRICT_CUTOFFS[name] for name in names if name in STRICT_CUTOFFS}

    presence_fp = prolif.Fingerprint(
        names,
        parameters=presence,
        count=config.analysis.count_all_combinations,
        vicinity_cutoff=config.analysis.vicinity_cutoff_a,
    )
    strict_fp = prolif.Fingerprint(
        names,
        parameters=strict,
        count=config.analysis.count_all_combinations,
        vicinity_cutoff=config.analysis.vicinity_cutoff_a,
    )

    observations: list[Observation] = []
    for frame, coordinates in sorted(frames.items()):
        ligand_molecule = to_prolif(ligand, coordinates)
        protein_molecule = to_prolif(protein, coordinates)

        strict_keys = _keys_of(strict_fp.generate(ligand_molecule, protein_molecule, metadata=True))
        for key, metadata in _entries_of(
            presence_fp.generate(ligand_molecule, protein_molecule, metadata=True)
        ):
            interaction, ligand_residue, protein_residue = key
            # **`parent_indices` を使う。`indices` は残基ローカルである。**
            #
            # ここは一度間違えた。実 PPI（リガンドが複数残基）で確かめて分かった:
            #
            #     GLN4.B の HBDonor:  indices=(0,1)  parent_indices=(52,53)
            #
            # `indices` はその残基の中の番号で、`parent_indices` が分子の中の番号。
            # `indices` をテンプレートの `parent_indices` に食わせると**分子の先頭
            # 残基の原子を指す**ので、最初の残基以外すべてで帰属が壊れる
            # （実測で GLN4 の相互作用が PHE1 の原子として記録されていた）。
            # 単一残基のリガンドでは両者が一致するので、低分子のテストでは露見しない。
            ligand_atoms = tuple(
                int(ligand.parent_indices[index]) for index in metadata["parent_indices"]["ligand"]
            )
            protein_atoms = tuple(
                int(protein.parent_indices[index])
                for index in metadata["parent_indices"]["protein"]
            )
            protein_chain, protein_resseq, protein_resname = _residue_of(protein_residue)
            ligand_chain, ligand_resseq, ligand_resname = _residue_of(ligand_residue)
            protein_chain, protein_resseq, protein_icode, protein_resname = identified_residue(
                identity_of, protein_atoms, (protein_chain, protein_resseq, protein_resname)
            )
            ligand_chain, ligand_resseq, ligand_icode, ligand_resname = identified_residue(
                identity_of, ligand_atoms, (ligand_chain, ligand_resseq, ligand_resname)
            )
            angles = _angles_of(str(interaction), metadata)
            observations.append(
                Observation(
                    frame=int(frame),
                    interaction=str(interaction),
                    protein_chain=protein_chain or protein.chain,
                    protein_resseq=protein_resseq,
                    protein_resname=protein_resname,
                    protein_icode=protein_icode,
                    ligand_icode=ligand_icode if ligand_is_protein else "",
                    # **帰属できなかった接触は印を付ける。** 記録は残すが、
                    # 入力 PDB 由来の必須点からは外す（`exports/kagiana_query.py`）。
                    #
                    # **入力 PDB の残基を要求するのは受容体側だけ。** レビュー指摘
                    # [P1]: 低分子モードでは配位子は SMILES / SDF から作るので
                    # 入力 PDB に原子が無い。両側を要求していたので、**通常の
                    # 低分子入力で検索点が 2 点から 0 点になった**（CSV と PyMOL
                    # には出ていて `point_from_fdef=true`、環中心の誤差 0.00058 Å
                    # なのに、2 行とも `identity_unresolved` が付いた）。
                    # 配位子側を要求するのは PPI（配位子も入力 PDB の鎖）のとき。
                    identity_unresolved=not (
                        identity_resolved(identity_of, protein_atoms)
                        and (
                            identity_resolved(identity_of, ligand_atoms)
                            if ligand_is_protein
                            else True
                        )
                    ),
                    protein_atoms=protein_atoms,
                    ligand_atoms=ligand_atoms,
                    ligand_chain=(ligand_chain or ligand.chain) if ligand_is_protein else "",
                    ligand_resseq=ligand_resseq if ligand_is_protein else 0,
                    ligand_resname=ligand_resname if ligand_is_protein else "",
                    distance=float(metadata.get("distance", float("nan"))),
                    angle=angles[0][1] if angles else float("nan"),
                    angles=angles,
                    strict=_atom_pair_key(interaction, ligand_residue, protein_residue, metadata)
                    in strict_keys,
                )
            )

    return FingerprintResult(
        observations=observations,
        n_frames=len(frames),
        parameters={
            "presence": _jsonable(presence),
            "strict": _jsonable(strict),
            "vicinity_cutoff_a": config.analysis.vicinity_cutoff_a,
            "count": config.analysis.count_all_combinations,
            "n_jobs": 1,
            "ligand_is_protein": ligand_is_protein,
            "bond_orders": "RDKit の残基テンプレート（MDAnalysis の推測は使わない）",
        },
        versions={
            "prolif": str(prolif.__version__),
            "MDAnalysis": str(MDAnalysis.__version__),
        },
    )


def _entries_of(ifp: Any) -> Any:
    """ProLIF の 1 フレーム分の結果を ((種, リガンド残基, タンパク質残基), metadata) に開く。"""
    for (ligand_residue, protein_residue), interactions in ifp.items():
        for interaction, occurrences in interactions.items():
            for metadata in occurrences:
                yield (interaction, ligand_residue, protein_residue), metadata


def _atom_pair_key(
    interaction: Any, ligand_residue: Any, protein_residue: Any, metadata: dict[str, Any]
) -> tuple[str, str, str, tuple[int, ...], tuple[int, ...]]:
    """**原子対まで含めた鍵。** strict の照合に使う。

    残基ペアだけで照合すると、同じ残基ペアに角度の足りた 3.0 Å と 3.4 Å の
    水素結合があるとき、**3.2 Å の strict を満たすのは前者だけなのに両方に
    strict が付く**（実測で踏んだ指摘）。さらに下流が strict を組み合わせ数で
    数えるので、同一フレームに strict な原子対が 2 組あると
    `occupancy=1.0, occupancy_strict=2.0` という**不可能な値**になっていた。

    `parent_indices` は分子の中の番号なので、両側を入れれば原子対が一意に決まる。
    """
    parents = metadata.get("parent_indices") or {}
    return (
        str(interaction),
        str(ligand_residue),
        str(protein_residue),
        tuple(int(index) for index in parents.get("ligand", ())),
        tuple(int(index) for index in parents.get("protein", ())),
    )


def _keys_of(ifp: Any) -> set[tuple[str, str, str, tuple[int, ...], tuple[int, ...]]]:
    """strict で成立した鍵の集合。**原子対まで含める**（`_atom_pair_key`）。"""
    return {
        _atom_pair_key(interaction, ligand_residue, protein_residue, metadata)
        for (ligand_residue, protein_residue), interactions in ifp.items()
        for interaction, occurrences in interactions.items()
        for metadata in occurrences
    }


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return list(value)
    return value


__all__ = [
    "FingerprintResult",
    "Observation",
    "interaction_names",
    "run_fingerprint",
]
