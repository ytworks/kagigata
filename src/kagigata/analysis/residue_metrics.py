"""フレームから残基ごとの量を出す。`stages/analyze.py` から切り出した（`analysis` 層に置く。`stages/*` は互いを import しない規約のため）。

**どれも「この数字をどこまで信じてよいか」か「どの残基を模倣すべきか」を
読者に伝えるための量**である（計画 §1.3 の「正直さのための列」）。

- 側鎖の RMSF: 主鎖が剛直でも側鎖が揺れていれば、点の意味が変わる
- 二次構造と相対埋没度: ヘリックスの一面を埋める残基と、ループの先端で偶然
  触っている残基は、設計上まったく別物である
- ポケットの状態: 二峰性なら単一の平均点を出すのは誤りである（計画 §2）
- フィーチャの局所環境: その原子が何に付いているか（芳香環上の窒素と脂肪鎖上の
  窒素では置き換えの自由度が違う）

`analyze.py` が 600 行の上限に当たったときの継ぎ目で、区切りとしても自然である
— あちらは「軌道を回して束を作る」、ここは「残基ごとの量を出す」。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..config.schema import Config

#: 主鎖の原子名。**ここに置くのは層のため。** `annotate` はこの下の層
#: （`residue_metrics`）を import するので、逆向きにすると循環する。
BACKBONE_ATOM_NAMES = frozenset({"N", "CA", "C", "O", "OXT"})

#: フィーチャの局所環境を広げる結合数。1 では官能基が切れ、3 以上では
#: 分子の大半が入って「局所」でなくなる。
FEATURE_ENVIRONMENT_BONDS = 2


def _element_of(atom: Any) -> str:
    element = getattr(atom, "element", "")
    if element:
        return str(element)
    name = str(getattr(atom, "name", ""))
    return name[0] if name else "C"


def _chain_of(atom: Any) -> str:
    for attribute in ("chainID", "segid"):
        value = getattr(atom, attribute, "")
        if value:
            return str(value)
    return "A"


def residue_key(chain: str, resseq: Any, icode: str = "") -> str:
    """残基別の指標を引く鍵。**挿入コードまで入れる。**

    レビュー指摘 [P1]: 鎖と整数番号だけで辞書を作っていたので、`113` と
    `113A` が同じ鍵になり**別残基の値で上書き**された。実測 — LEU113 の側鎖を
    交互に 2 Å 動かした軌道で、通常番号なら LEU113 の側鎖 RMSF は 1.0026 Å・
    TYR114 は 0.0048 Å。座標を変えずに TYR を 113A に採番し直すだけで
    **両方が 0.0048 Å** になり、プロトン化注意フラグも反転した（実際に動いた
    側鎖を「固定に近い」と読めてしまう）。

    作る側と引く側の両方でこの関数を通す。
    """
    return f"{chain}:{int(resseq)}{str(icode or '').strip()}"


def identity_key_of(
    atom: Any, identity_of: dict[int, tuple[str, int, str, str, str]] | None
) -> str:
    """原子 1 つから残基の鍵を作る。**入力 PDB の同定を優先する。**

    トポロジ側（部分集合 PDB）は挿入コードを持たないので、対応表があるなら
    そちらを使う。無ければトポロジの鎖と番号に落ちる。
    """
    if identity_of:
        found = identity_of.get(int(getattr(atom, "index", -1)))
        if found is not None:
            chain, resseq, icode, _resname, _name = found
            return residue_key(chain, resseq, icode)
    return residue_key(_chain_of(atom), int(getattr(atom, "resid", 0)))


def _sidechain_rmsf(
    universe: Any,
    restored: dict[int, np.ndarray],
    identity_of: dict[int, tuple[str, int, str, str, str]] | None = None,
) -> dict[str, float]:
    """残基ごとの側鎖重原子の RMSF（Å）。鍵は `residue_key`。

    **重ね合わせ済みの座標から計算する。** 生の座標だと全体の並進・回転が
    混ざって、側鎖が動いていなくても大きな値が出る。`restored` は剛直コアで
    入力座標系に合わせたものなので、ここで得られるのは残基内部の揺らぎである。

    水素と主鎖は除く（主鎖の揺らぎは `frame_verdict` と `protein_in_rigid_core`
    が別に伝えている）。
    """
    if not restored:
        return {}
    frames = np.stack([restored[key] for key in sorted(restored)])
    out: dict[str, float] = {}
    for residue in universe.residues:
        indices = [
            int(atom.index)
            for atom in residue.atoms
            if str(atom.name).strip().upper() not in BACKBONE_ATOM_NAMES
            and not str(atom.name).strip().upper().startswith("H")
            and _element_of(atom) != "H"
        ]
        if not indices:
            continue
        positions = frames[:, indices, :]
        mean = positions.mean(axis=0)
        # 各原子の時間平均からのずれを二乗平均し、残基内の原子で平均する。
        per_atom = np.sqrt(np.mean(np.sum((positions - mean) ** 2, axis=2), axis=0))
        out[identity_key_of(residue.atoms[0], identity_of)] = round(float(per_atom.mean()), 4)
    return out


def _residue_shape(
    inputs: Any,
    restored: dict[int, np.ndarray],
    identity_of: dict[int, tuple[str, int, str, str, str]] | None = None,
) -> dict[str, Any]:
    """残基ごとの二次構造と相対埋没度。鍵は `residue_key`（挿入コードまで）。

    **mdtraj で計算する**（DSSP と Shrake-Rupley の両方を持っている）。
    フレームごとに出して時間平均・最頻値を取る。

    - `secondary_structure`: DSSP の記号の**最頻値**（H/E/C など）。平均では
      意味を持たないので最頻値を使う。
    - `rel_burial`: 複合体の中での SASA を、**リガンド鎖だけを取り出したときの
      SASA** で割り、1 から引いた値。0 なら完全に露出、1 なら完全に埋没。
      参照状態を「単離したリガンド鎖」に取るのは、**界面で何が埋まったか**を
      測りたいからである（伸びたペプチドを参照にすると、ヘリックス自身の
      折り畳みによる埋没が混ざる）。
    """
    if not restored or not inputs.ligand_is_protein:
        return {}
    try:
        import mdtraj
    except Exception:  # pragma: no cover - mdtraj はロックに入っている
        return {}

    topology = mdtraj.load_topology(str(inputs.topology))
    # 重ね合わせ済みの座標を nm にして mdtraj のトラジェクトリにする。
    coordinates = np.stack([restored[key] for key in sorted(restored)]) / 10.0
    trajectory = mdtraj.Trajectory(coordinates, topology)

    ligand_chains = {chain.upper() for chain in inputs.ligand_chains}
    ligand_atoms = [
        atom.index
        for atom in topology.atoms
        if str(getattr(atom.residue.chain, "chain_id", "") or "").upper() in ligand_chains
    ]
    if not ligand_atoms:
        return {}

    out: dict[str, Any] = {}
    try:
        codes = mdtraj.compute_dssp(trajectory, simplified=True)
    except Exception:
        codes = None

    try:
        complex_sasa = mdtraj.shrake_rupley(trajectory, mode="residue").mean(axis=0)
        alone = trajectory.atom_slice(ligand_atoms)
        alone_sasa = mdtraj.shrake_rupley(alone, mode="residue").mean(axis=0)
    except Exception:
        complex_sasa = alone_sasa = None

    alone_residues = (
        {
            (
                str(getattr(residue.chain, "chain_id", "") or "").upper(),
                int(residue.resSeq),
            ): index
            for index, residue in enumerate(alone.topology.residues)
        }
        if alone_sasa is not None
        else {}
    )

    for index, residue in enumerate(topology.residues):
        chain = str(getattr(residue.chain, "chain_id", "") or "").upper()
        if chain not in ligand_chains:
            continue
        first = next(iter(residue.atoms), None)
        icode = ""
        if identity_of is not None and first is not None:
            found = identity_of.get(int(first.index))
            if found is not None:
                chain, _resseq, icode, _resname, _name = (
                    found[0],
                    found[1],
                    found[2],
                    found[3],
                    found[4],
                )
        key = residue_key(chain, int(residue.resSeq), icode)
        record: dict[str, Any] = {}
        if codes is not None and index < codes.shape[1]:
            column = [str(value) for value in codes[:, index] if str(value) != "NA"]
            if column:
                record["secondary_structure"] = max(set(column), key=column.count)
        reference = alone_residues.get((chain, int(residue.resSeq)))
        if complex_sasa is not None and reference is not None and alone_sasa[reference] > 0:
            buried = 1.0 - float(complex_sasa[index]) / float(alone_sasa[reference])
            record["rel_burial"] = round(max(0.0, min(1.0, buried)), 4)
        if record:
            out[key] = record
    return out


def _pocket_states(fits: list[float], config: Config) -> dict[str, Any]:
    """fit RMSD からポケットの状態を数える。

    **二峰性なら単一の平均点を出すのは誤りである**（計画 §2）。ここでは
    1 本の run の中での分布を見て、状態の数と各フレームの所属を返す。

    判定は `frame` の閾値を再利用する: GREEN の閾値を**状態の分かれ目**として
    使い、それを跨ぐ分布なら 2 状態と見る。独立な閾値を増やさないのは、
    「どの fit RMSD を別の状態と見るか」の基準を 1 箇所に保つため。
    """
    if not fits:
        return {"n_states": 0, "state_of_frame": {}}
    values = np.asarray(fits, dtype=float)
    threshold = float(config.frame.verdict_green_a)
    above = values >= threshold
    fraction = float(above.mean())
    minimum = float(config.analysis.subsite_min_fraction)
    # **両側が `subsite_min_fraction` 以上を占めたときだけ 2 状態と見る。**
    # 片側が僅かなら、それは外れフレームであって別の状態ではない。
    if minimum <= fraction <= 1.0 - minimum:
        return {
            "n_states": 2,
            "threshold_a": threshold,
            "fraction_above": round(fraction, 4),
            "state_of_frame": {index: int(flag) for index, flag in enumerate(above.tolist())},
        }
    return {
        "n_states": 1,
        "threshold_a": threshold,
        "fraction_above": round(fraction, 4),
        "state_of_frame": dict.fromkeys(range(len(values)), 0),
    }


def _annotate_feature_environment(groups: list[Any], ligand_template: Any) -> None:
    """各束に配位子フィーチャの局所 SMILES を付ける。

    **フィーチャの原子から 2 結合ぶん広げた部分構造**を SMILES にする。
    `ligand_atom_names` が「どの原子か」を伝えるのに対し、こちらは
    「その原子が何に付いているか」を伝える（芳香環上の窒素と脂肪鎖上の窒素は、
    設計のとき置き換えの自由度がまったく違う）。

    広げる幅を 2 にしたのは、1 だと官能基が切れ（カルボキシラートが C-O に
    なる）、3 以上だと分子の大半が入って「局所」でなくなるため。
    """
    molecule = getattr(ligand_template, "molecule", None)
    if molecule is None:
        return
    from rdkit import Chem

    parent = {int(value): index for index, value in enumerate(ligand_template.parent_indices)}
    for group in groups:
        local = [parent[index] for index in group.ligand_atom_indices if index in parent]
        if not local:
            continue
        wanted = set(local)
        for _step in range(FEATURE_ENVIRONMENT_BONDS):
            for index in list(wanted):
                atom = molecule.GetAtomWithIdx(index)
                wanted.update(neighbour.GetIdx() for neighbour in atom.GetNeighbors())
        try:
            group.extra["ligand_feature_env_smiles"] = Chem.MolFragmentToSmiles(
                molecule, atomsToUse=sorted(wanted), canonical=True
            )
        except Exception:
            # 部分構造が SMILES にできないことはある。空のままにする
            # （偽の文字列を入れない）。
            continue


__all__ = [
    "FEATURE_ENVIRONMENT_BONDS",
    "annotate_feature_environment",
    "pocket_states",
    "residue_shape",
    "sidechain_rmsf",
]

# 外から呼ぶ名前（`analyze.py` は下線付きで呼んでいたので別名も残す）。
sidechain_rmsf = _sidechain_rmsf
residue_shape = _residue_shape
pocket_states = _pocket_states
annotate_feature_environment = _annotate_feature_environment
