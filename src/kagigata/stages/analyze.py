"""軌道から出力 CSV までの尾部。**両ユースケース共通。**

ここが M2 の完了条件にあたる処理で、MD も GPU も要らない（軌道が既にあればよい）。
流れ:

    軌道 → PBC 修正 → 剛直コアの決定 → フレームごとの重ね合わせ
         → ProLIF（presence / strict）→ 点と方向の抽出 → 束にまとめる
         → 統計と順位付け → CSV / PyMOL / kagiana クエリ

**点を拾うのは重ね合わせの後。** 順序を逆にすると、出力座標が MD の箱の座標系に
なってしまい、入力 PDB に重ねられない。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .. import jsonio
from ..analysis.annotate import annotate, summarise_directions
from ..analysis.charge_record import _charge_record
from ..analysis.fingerprint import FingerprintResult, run_fingerprint
from ..analysis.grouping import _group_observations
from ..analysis.pose_qc import pose_qc_of
from ..analysis.rank import GroupedObservations, RankedInteraction, rank_groups
from ..analysis.residue_metrics import (
    _annotate_feature_environment,
    _chain_of,
    _element_of,
    _pocket_states,
    _residue_shape,
    _sidechain_rmsf,
    identity_key_of,
)
from ..config.schema import Config
from ..errors import ErrorCode
from ..frame import RigidCore, rigid_core_from_reference, superpose
from ..frame.diagnostics import summarise
from ..frame.rigidcore import MIN_CORE_ATOMS, RigidCoreError
from ..prep.membrane import is_lipid


@dataclass
class TrajectoryInput:
    """解析する 1 本の軌道。

    鎖を名前で指定する（MDAnalysis の選択文字列ではない）。分子は RDKit に
    残基テンプレートから作らせるので、鎖で切り出せれば足りる。
    """

    run_id: str
    topology: Path
    trajectory: Path
    ligand_chains: tuple[str, ...]
    protein_chains: tuple[str, ...]
    #: リガンドがタンパク質鎖か（PPI）。
    ligand_is_protein: bool = False
    #: **入力 PDB との原子対応**（`frame/inputframe.py`）。出力座標を入力 PDB の
    #: 座標系に戻すために要る。`None` だと参照はトポロジの座標になり、
    #: **`coord_frame` 列が嘘になる**（`addSolvent` が溶質を箱中心へ移しているため）。
    #: 合成フィクスチャのテストでは、トポロジ自身が入力なので `None` でよい。
    input_frame: Any | None = None
    #: ポケットのアンカー座標（入力 PDB の座標系）。低分子モードで要る
    #: （低分子は SMILES 由来なので入力 PDB に無い）。
    anchor_positions: np.ndarray | None = None
    #: 配位子の化学を持つ SDF（低分子モード）。**PDB は形式電荷も結合次数も
    #: 持たない**ので、これが無いと `Cationic` / `Aromatic` / `PosIonizable` が
    #: 原理的に検出されない（実測でベンザミジンが `NC(N)C1CCCCC1` になった）。
    ligand_sdf: Path | None = None
    #: PPI で、リガンド側の**設計対象をペプチド断片に限る**残基範囲
    #: （CSV の `LIGAND_RESID_RANGE`、両端を含む）。`None` なら鎖全体。
    #:
    #: **MD は鎖全体を流す。** 範囲外の残基はペプチドの立体配座を保つのに必要で、
    #: 切り落とすと断片が解けてしまう。ここで絞るのは**出力**であって、系ではない。
    #: レビュー指摘 [P2]: 以前は provenance に書くだけで、範囲外の残基の
    #: ドナーが**断片の設計制約として出ていた**（19-26 を指定しても 18 や 27 の
    #: 相互作用が出る）。
    ligand_resid_range: tuple[int, int] | None = None
    #: 低分子モードのドッキングボックス（中心・辺長、Å）。**ポーズ品質管理の
    #: `qc.box_margin_a` に要る。** 渡さないとボックス逸脱の検査が死ぬ
    #: （設定にあるのに効かない。レビュー指摘 [P1]）。
    box_centre: tuple[float, float, float] | None = None
    box_edges: tuple[float, float, float] | None = None
    #: 低分子の**投入ポーズ**の座標（入力 PDB の座標系、リガンド原子の順）。
    #: 低分子は入力 PDB に存在しないので参照座標が NaN になる。ポーズ品質
    #: 管理の「投入ポーズからどれだけ動いたか」はこれが無いと測れない
    #: （レビュー指摘 [P1]: 平衡化中に 12 Å 移った run が 0 Å で合格した）。
    input_conformer: Any | None = None


@dataclass
class AnalyzeResult:
    """尾部の結果。"""

    ranked: list[RankedInteraction] = field(default_factory=list)
    frame_diagnostics: dict[str, Any] = field(default_factory=dict)
    versions: dict[str, str] = field(default_factory=dict)
    parameters: dict[str, Any] = field(default_factory=dict)
    n_frames: int = 0
    #: run ごとに**解析したフレーム数**。`frames.parquet` の網羅性を
    #: 照合するのに要る（レビュー指摘 [P1]: 40 フレームの軌道に対して
    #: フレーム 0 だけを記録しても `gc` が軌道を消せた）。
    #:
    #: 棄却された run は入らない（束に入れていないので記録にも出ない）。
    frames_by_run: dict[str, int] = field(default_factory=dict)
    #: QC で棄却された run の `(run_id, 理由)`。**空でなく、かつ
    #: `frames_by_run` が空なら「全棄却」**で、結果 0 件は科学的な結論では
    #: なく判定不能である（レビュー指摘 [P1]）。
    rejected_runs: list[dict[str, Any]] = field(default_factory=list)


def _spread_identity_within_residues(
    universe: Any, identity_of: dict[int, tuple[str, int, str, str, str]]
) -> dict[str, Any]:
    """トポロジ残基の中で、対応が付いた原子の残基帰属を残りの原子へ広げる。

    同じ残基の原子が**複数の入力残基**を指しているときは広げない（どれか
    決まらないので未帰属のまま）。原子名はその原子自身のものを使う。
    """
    spread = dict(identity_of)
    for residue in getattr(universe, "residues", ()) or ():
        atoms = list(getattr(residue, "atoms", ()) or ())
        resolved = {
            (found[0], found[1], found[2], found[3])
            for atom in atoms
            if (found := identity_of.get(int(getattr(atom, "index", -1)))) is not None
        }
        if len(resolved) != 1:
            continue
        chain, resseq, icode, resname = next(iter(resolved))
        for atom in atoms:
            index = int(getattr(atom, "index", -1))
            if index not in spread:
                spread[index] = (chain, resseq, icode, resname, str(getattr(atom, "name", "")))
    return spread


def _core_for_run(core: RigidCore, first_run: Any, run: Any, config: Config) -> RigidCore:
    """共有の剛直コアを、その run のローカル原子番号に読み替える。

    先頭 run と同じ原子集合なら何もしない（普通のレプリカ）。保存範囲が違う
    場合は、入力 PDB の原子 ID を介して引き直す。引き直せる原子が足りなければ
    **理由を名指しして落ちる** — 正常な単独結果を「座標不良」として扱わない。
    """
    if run is first_run:
        return core
    first_frame = getattr(first_run, "input_frame", None)
    frame = getattr(run, "input_frame", None)
    if first_frame is None or frame is None:
        return core
    if first_frame.n_topology_atoms == frame.n_topology_atoms:
        return core  # 同じ原子集合（普通のレプリカ）

    # 入力 PDB の原子番号 → この run のローカル番号。
    local_of_input = {int(value): int(key) for key, value in frame.atom_map.items()}
    wanted: list[int] = []
    reference: list[Any] = []
    for position, local in enumerate(core.indices):
        input_index = first_frame.atom_map.get(int(local))
        if input_index is None:
            continue
        found = local_of_input.get(int(input_index))
        if found is None:
            continue
        wanted.append(found)
        reference.append(core.reference[position])
    if len(wanted) < MIN_CORE_ATOMS:
        raise RigidCoreError(
            ErrorCode.REFERENCE_FRAME_UNRELIABLE,
            f"{run.run_id}: 先頭レプリカと共通の基準原子が {len(wanted)} 個しかない"
            f"（{MIN_CORE_ATOMS} 個以上必要）。保存範囲（`md.keep_cutoff_a` / "
            "`md.keep_all_solute`）がレプリカ間で違う",
            "レプリカの保存範囲を揃えるか、`--force-rerun md` で作り直すこと",
            locus={"run": run.run_id},
        )
    return RigidCore(
        indices=np.array(wanted, dtype=int),
        reference=np.array(reference, dtype=float),
        residues=core.residues,
        selection={**core.selection, "remapped_for": run.run_id, "n_atoms": len(wanted)},
    )


def build_rigid_core(
    universe: Any,
    ligand_indices: np.ndarray,
    config: Config,
    *,
    input_frame: Any | None = None,
    anchor_positions: np.ndarray | None = None,
) -> RigidCore:
    """剛直コアを決める。**参照座標は入力 PDB から取る。**

    `input_frame` を渡すと、参照座標は入力 PDB のものになる（対応の無い原子は NaN で、
    候補から外れる）。渡さないとトポロジの座標が参照になるが、**それは MD の箱の
    座標系**なので、本番の経路では必ず渡す。渡さない経路を残しているのは、
    トポロジ自身が入力である合成フィクスチャのテスト用。

    **一度だけ決めて固定する。** フレームごとに選び直すと選択自体が揺れて、
    座標系が静かに動く。
    """
    atoms = universe.atoms
    reference = (
        input_frame.reference_positions() if input_frame is not None else atoms.positions.copy()
    )
    # **脂質を剛直コアに入れてはいけない**（計画 §6.6）。脂質は動くので、
    # 重ね合わせの土台にすると座標系が揺れてポケットの座標がずれる。
    # 配位子と同じ扱い（候補から外す）にする。
    excluded = np.concatenate(
        [np.asarray(ligand_indices, dtype=int), _lipid_indices(universe)]
    ).astype(int)
    # **残基の鍵は入力 PDB の同定から作る。** トポロジ側は挿入コードを
    # 持たないので、`113` と `113A` が同じ鍵になる（レビュー指摘 [P1]）。
    identity_of: dict[int, tuple[str, int, str, str, str]] = {}
    if input_frame is not None:
        from ..frame.inputframe import identities_by_topology_atom

        try:
            identity_of = identities_by_topology_atom(input_frame)
        except (OSError, ValueError):
            identity_of = {}
    return rigid_core_from_reference(
        reference,
        atom_names=[str(name) for name in atoms.names],
        chain_ids=[_chain_of(atom) for atom in atoms],
        residue_numbers=[int(resid) for resid in atoms.resids],
        residue_keys=[identity_key_of(atom, identity_of) for atom in atoms],
        elements=[_element_of(atom) for atom in atoms],
        ligand_indices=excluded,
        anchor_positions=anchor_positions,
        cutoff_a=config.frame.rigid_core_cutoff_a,
        backbone_only=config.frame.backbone_only,
    )


def _with_known_chemistry(template: Any, sdf: Path) -> Any:
    """配位子テンプレートの分子を、SDF の**既知の化学**に差し替える。

    `parent_indices`（部分集合トポロジでの原子番号）はそのまま使う。原子の順序は
    系を組むときに `posed.GetAtoms()` の順で置いたので一致する（実測で確認:
    部分集合の LIG 原子名が N1..H18 の昇順）。

    **なぜ必要か**（実測）: 解析は部分集合トポロジ（PDB）から分子を復元するが、
    PDB は形式電荷も結合次数も持たない。`LIG` は残基テンプレートに無いので
    距離だけの単結合で組まれ、ベンザミジン（`NC(=[NH2+])c1ccccc1`）が
    `NC(N)C1CCCCC1` になった — **電荷も芳香性も二重結合も失われる**。
    その状態では `Cationic` / `Anionic` / `CationPi` / `PiStacking` と、
    対応する `PosIonizable` / `NegIonizable` / `Aromatic` が原理的に検出されない。
    """
    from rdkit import Chem

    from ..analysis.molecules import ChainTemplate

    supplier = Chem.SDMolSupplier(str(sdf), removeHs=False, sanitize=True)
    molecule = next(iter(supplier), None)
    if molecule is None:
        raise ValueError(
            f"{sdf} から配位子を読めない。系の組み立てが SDF を書いているか確かめること"
        )
    if molecule.GetNumAtoms() != len(template.parent_indices):
        raise ValueError(
            f"{sdf} の原子数 {molecule.GetNumAtoms()} が軌道の配位子原子数 "
            f"{len(template.parent_indices)} と合わない。原子の順序か部分集合の"
            "選択が変わっている"
        )
    return ChainTemplate(
        chain=template.chain,
        molecule=molecule,
        parent_indices=template.parent_indices,
        n_residues=template.n_residues,
    )


def _fill_absent_runs(groups: Any, frames_by_run: dict[str, int]) -> None:
    """観測されなかった run を「全フレーム不成立」で埋める。

    **run 等重みの前提を成り立たせるため**（計画 §4.1）。束は観測があった run に
    だけ項目を持つので、埋めないと母数が「見えた run の数」になり、占有率も
    再現性も過大評価になる。
    """
    for group in groups:
        for run_id, n_frames in frames_by_run.items():
            if run_id not in group.series_by_run:
                group.series_by_run[run_id] = np.zeros(n_frames, dtype=bool)
        for run_id, n_frames in frames_by_run.items():
            series = group.series_by_run[run_id]
            if len(series) < n_frames:
                # セグメントが途中で切れた run。足りない分は不成立とする。
                padded = np.zeros(n_frames, dtype=bool)
                padded[: len(series)] = series
                group.series_by_run[run_id] = padded


def _lipid_indices(universe: Any) -> np.ndarray:
    """脂質の原子番号。剛直コアから外す。"""

    return np.array(
        [int(atom.index) for atom in universe.atoms if is_lipid(str(atom.resname))],
        dtype=int,
    )


def analyze_trajectory(
    inputs: TrajectoryInput,
    config: Config,
    *,
    reference_positions: np.ndarray | None = None,
    core: RigidCore | None = None,
) -> tuple[list[GroupedObservations], dict[str, Any], FingerprintResult]:
    """1 本の軌道を解析して、束と診断を返す。

    `core` を渡せるようにしているのは、**全 run をプールした剛直コア**を使うため。
    run ごとに決めると `sigma_between_run` が比較不能になる。
    """
    import MDAnalysis as mda

    from ..analysis.molecules import load_templates

    templates = load_templates(inputs.topology)
    ligand_template = templates.group(inputs.ligand_chains)
    protein_template = templates.group(inputs.protein_chains)
    if inputs.ligand_sdf is not None:
        ligand_template = _with_known_chemistry(ligand_template, inputs.ligand_sdf)

    # **セグメントが複数あるときは `*` で展開する。**
    #
    # `str()` をリストに当てると `"['a.xtc', 'b.xtc']"` という 1 個の文字列に
    # なり、MDAnalysis が形式を判定できずに落ちる（実測:
    # `Unknown coordinate trajectory format 'XTC')]'`）。セグメントが 1 本の
    # ときは通るので、**中断・再開して 2 本になった run だけが落ちていた** —
    # つまりこの経路は一度も通っていなかった。
    segments = (
        [str(path) for path in inputs.trajectory]
        if isinstance(inputs.trajectory, (list, tuple))
        else [str(inputs.trajectory)]
    )
    universe = mda.Universe(str(inputs.topology), *segments)
    reference = (
        reference_positions
        if reference_positions is not None
        else (
            inputs.input_frame.reference_positions()
            if inputs.input_frame is not None
            else mda.Universe(str(inputs.topology)).atoms.positions.copy()
        )
    )
    rigid = (
        core
        if core is not None
        else build_rigid_core(
            universe,
            ligand_template.parent_indices,
            config,
            input_frame=inputs.input_frame,
            anchor_positions=inputs.anchor_positions,
        )
    )

    # **重ね合わせてから点を拾う。** 順序を逆にすると出力座標が MD の箱の座標系に
    # なり、入力 PDB に重ねられない。だから検出には復元済みの座標を渡す。
    restored: dict[int, np.ndarray] = {}
    fits: list[float] = []
    for frame in universe.trajectory:
        coordinates, fit = superpose(frame.positions, rigid.indices, rigid.reference)
        restored[int(frame.frame)] = coordinates
        fits.append(fit)

    # **残基の同定は入力 PDB から取る。** 解析が読む部分集合トポロジは PDB
    # 経由なので、挿入コードが落ち、負の残基番号が 9999 になる（レビュー指摘
    # [P1]。`frame/inputframe.py` の `identities_by_topology_atom`）。
    identity_of = None
    if inputs.input_frame is not None:
        from ..frame.inputframe import identities_by_topology_atom

        try:
            identity_of = identities_by_topology_atom(inputs.input_frame)
            # **同じ残基の中で広げる。** レビュー指摘 [P1]: 旧軌道では一部の
            # 原子だけが曖昧で対応を外されるが、残基の帰属は残りの原子から
            # 決まる。決まるなら広げ、決まらない残基はそのまま未帰属にする。
            identity_of = _spread_identity_within_residues(universe, identity_of)
        except (OSError, ValueError):
            identity_of = None  # 入力 PDB が読めないなら、トポロジの同定に委ねる

    fingerprint = run_fingerprint(
        ligand_template,
        protein_template,
        restored,
        config,
        ligand_is_protein=inputs.ligand_is_protein,
        identity_of=identity_of,
    )

    diagnostics = summarise(fits, config.frame.verdict_green_a, config.frame.verdict_amber_a)
    # **電荷の割り当てを記録に残す。** これが無いと「塩橋が出ない」と
    # 「塩橋が検出できない」を区別できない（`analysis/charges.py` に実測の経緯）。
    # 結合次数が知覚されなかった残基はここに名前で出る。
    diagnostics["charges"] = _charge_record(templates, inputs)
    # **残基ごとの側鎖の揺らぎ。** 出力列 `protein_sidechain_rmsf`。
    # `rmsf`（ファーマコフォア点の揺らぎ）とは別の量で、「その残基の側鎖が
    # そもそも動いているか」を伝える。主鎖は剛直でも側鎖が揺れていれば、
    # その点を設計の制約として使うときの意味が変わる。
    diagnostics["sidechain_rmsf"] = _sidechain_rmsf(universe, restored, identity_of)
    # **リガンド側残基の二次構造と相対埋没度。** PPI の出力列
    # `secondary_structure` と `ligand_res_rel_burial`。どちらも
    # 「どの残基を模倣すべきか」の判断に使う（ヘリックスの一面を埋める残基と、
    # ループの先端で偶然触っている残基は、設計上まったく別物である）。
    diagnostics["residue_shape"] = _residue_shape(inputs, restored, identity_of)
    # **ポケットの状態。** 出力列 `pocket_state_id` / `n_pocket_states_observed`。
    # fit RMSD が二峰性なら、単一の平均点を出すのは誤りである（計画 §2）。
    diagnostics["pocket_states"] = _pocket_states(fits, config)
    # **ポーズの品質管理の材料。** 設定にあるのに読む経路が無かった
    # （レビュー指摘 [P1]）。離脱した軌道が占有率を静かに引き下げていた。
    # **投入ポーズの座標を渡す。** 渡さないと基準が最初の保存フレームになり、
    # 平衡化中に動いた分が見えない（レビュー指摘 [P1]）。
    diagnostics["qc"] = pose_qc_of(
        inputs, config, fingerprint, restored, ligand_template, reference
    )
    groups = _group_observations(
        fingerprint, restored, universe, inputs, config, reference, ligand_template
    )
    # **配位子フィーチャの局所環境。** 出力列 `ligand_feature_env_smiles`。
    # どの原子かは `ligand_atom_names` で分かるが、**その原子が何に付いているか**
    # は設計で別の情報である（芳香環上の窒素と脂肪鎖上の窒素は置き換えが違う）。
    _annotate_feature_environment(groups, ligand_template)
    return groups, diagnostics, fingerprint


def analyze(
    runs: list[TrajectoryInput],
    config: Config,
    *,
    md_ns_per_run: float,
) -> AnalyzeResult:
    """複数 run を解析して順位付けまで行う。

    **剛直コアは最初の run から決めて全 run で共有する。** run ごとに決めると
    `sigma_between_run` が違う物差しの比較になる。
    """
    import MDAnalysis as mda

    if not runs:
        return AnalyzeResult()

    from ..analysis.molecules import load_templates

    reference_universe = mda.Universe(str(runs[0].topology))
    # **参照は入力 PDB。** トポロジの座標は MD の箱の座標系なので参照にならない。
    reference = (
        runs[0].input_frame.reference_positions()
        if runs[0].input_frame is not None
        else reference_universe.atoms.positions.copy()
    )
    first_templates = load_templates(runs[0].topology)
    shared_core = build_rigid_core(
        reference_universe,
        first_templates.group(runs[0].ligand_chains).parent_indices,
        config,
        input_frame=runs[0].input_frame,
        anchor_positions=runs[0].anchor_positions,
    )

    merged: dict[tuple[str, int, str, str], GroupedObservations] = {}
    frames_by_run: dict[str, int] = {}
    rejected: list[dict[str, Any]] = []
    diagnostics: dict[str, Any] = {}
    versions: dict[str, str] = {}
    parameters: dict[str, Any] = {}
    n_frames = 0

    for run in runs:
        # **各レプリカのローカル番号に引き直す。**
        #
        # レビュー指摘 [P1]: 先頭レプリカで作った基準原子の「XTC 内番号」を
        # そのまま次のレプリカにも当てていた。保存範囲が違うレプリカ（10 Å で
        # 138 原子・11 Å で 193 原子）では番号の意味が違うので、単独では
        # どちらも RMSD 0.0047 Å・GREEN・検索 2 点なのに、統合すると 2 本目の
        # RMSD が 5.2627 Å になって棄却され検索 0 点、逆順では `IndexError`
        # になった。共有するのは**入力 PDB 上の原子 ID と参照座標**で、
        # ローカル番号は run ごとに対応表で引き直す。
        core_for_run = _core_for_run(shared_core, runs[0], run, config)
        groups, run_diagnostics, fingerprint = analyze_trajectory(
            run, config, reference_positions=reference, core=core_for_run
        )
        diagnostics[run.run_id] = run_diagnostics
        # **棄却された run は束に入れない。** 入れると「本当に存在しない」として
        # 扱われ、残りの run の占有率を引き下げる（計画 §5）。母数は
        # `qc` の集計に残るので、黙って捨てたことにはならない。
        if not run_diagnostics.get("qc", {}).get("passed", True):
            reasons = list(run_diagnostics["qc"].get("reasons", []))
            jsonio.progress("run_rejected", run=run.run_id, reasons=reasons)
            rejected.append(
                {
                    "run_id": run.run_id,
                    "reasons": reasons,
                    "measured": run_diagnostics["qc"].get("measured", {}),
                }
            )
            continue
        frames_by_run[run.run_id] = fingerprint.n_frames
        versions = fingerprint.versions
        parameters = fingerprint.parameters
        n_frames += fingerprint.n_frames
        for group in groups:
            existing = merged.get(group.key)
            if existing is None:
                merged[group.key] = group
                continue
            existing.series_by_run.update(group.series_by_run)
            # **座標とフラグは同じ順序で結合する。**
            #
            # レビュー指摘 [P1]: `points` だけを伸ばして `point_fdef_flags` を
            # 置いていたので、2 本の run を結合すると**座標 200 件・フラグ
            # 100 件**になった。サブサイトごとの判定は添字でフラグを引くので、
            # **run の順序だけで検索点が 0 点／1 点に変わった**。
            existing.points.extend(group.points)
            existing.point_fdef_flags.extend(group.point_fdef_flags)
            existing.points_by_run.update(group.points_by_run)
            existing.frames_by_run.update(group.frames_by_run)
            existing.directions.extend(group.directions)
            existing.distances.extend(group.distances)
            existing.angles.extend(group.angles)
            existing.strict_frames |= group.strict_frames
            # **原子名を合流させる。** 合流させていなかったので、2 本目以降の
            # run でだけ関与した原子が落ちていた（`protein_atoms` 列も同じ）。
            existing.protein_atom_names |= group.protein_atom_names
            existing.ligand_atom_names |= group.ligand_atom_names
            existing.ligand_atom_indices |= group.ligand_atom_indices
            # **観測単位の生記録も合流させる。** 合流させないと
            # `frames.parquet` に 1 本目の run しか入らず、`gc --level results`
            # が「記録に無い run の軌道がある」と言って拒否する
            # （そして記録自体も「全ての統計を再計算できる」を満たさない）。
            existing.records.extend(group.records)
            # 幾何に使った族と、fdef 由来かどうか。**どの run で測っても
            # 同じ化学なので同じ値になる**が、1 本目が点を作れなかった場合に
            # 落ちないよう or で束ねる。
            existing.geometry_family = existing.geometry_family or group.geometry_family
            existing.point_from_fdef = existing.point_from_fdef or group.point_from_fdef
            # **未帰属の印は論理和で束ねる。** レビュー指摘 [P1]: 束ねて
            # いなかったので、同じ 2 本のレプリカでも**処理順を逆にすると
            # 必須点の化学型が変わった**（新形式を先にすると `R106–LEU506` の
            # Donor が検索に入り、旧形式を先にすると同じ行に
            # `identity_unresolved` が付いて Donor が外れ、別の Hydrophobe が
            # 入った。20 フレームのデータは同一）。どちらの順でも「1 本でも
            # 未帰属の観測があれば未帰属」に倒す。
            existing.identity_unresolved = existing.identity_unresolved or group.identity_unresolved

    # **観測されなかった run を 0 で埋める。** これをしないと、
    # `series_by_run` に「見えた run だけ」が入り:
    #
    #   - `occupancy` が見えた run の中だけの平均になる（**過大評価**）
    #   - `reproducibility` が 1/1 = 1.0 になる（3 レプリカ中 1 本でも「完全に再現」）
    #
    # 実測で、陰性対照の 1 位が占有率 0.870・再現性 1.0 と報告された。実際は
    # 3 本のうち 1 本でしか見えておらず、run 等重みなら約 0.29 である。
    _fill_absent_runs(merged.values(), frames_by_run)

    worst = max(
        (str(value.get("verdict", "GREEN")) for value in diagnostics.values()),
        key=lambda verdict: {"GREEN": 0, "AMBER": 1, "RED": 2}.get(verdict, 0),
        default="GREEN",
    )
    ranked = rank_groups(
        list(merged.values()),
        config,
        frame_interval_ns=config.md.save_interval_ps / 1000.0,
        md_ns_per_run=md_ns_per_run,
        frame_verdict=worst,
    )
    # **run の一覧も渡す。** 補完の判定に「対応表に裏づけられた run」を
    # 選ぶため（先頭レプリカの形式で結果が変わってはいけない）。
    annotate(ranked, shared_core, diagnostics, runs[0], _chain_of, _element_of, runs)
    return AnalyzeResult(
        ranked=ranked,
        frame_diagnostics=diagnostics,
        versions=versions,
        parameters=parameters,
        n_frames=n_frames,
        frames_by_run=dict(frames_by_run),
        rejected_runs=rejected,
    )


__all__ = [
    "AnalyzeResult",
    "TrajectoryInput",
    "analyze",
    "analyze_trajectory",
    "build_rigid_core",
    "summarise_directions",
]
