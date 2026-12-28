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

from ..analysis.annotate import annotate, summarise_directions
from ..analysis.candidates import drop_shadowed_candidates
from ..analysis.charge_record import _charge_record
from ..analysis.feature_record import ligand_feature_record as _ligand_feature_record
from ..analysis.fingerprint import FingerprintResult, run_fingerprint
from ..analysis.grouping import _group_observations
from ..analysis.merge import merge_into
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
from ..frame import RigidCore, rigid_core_from_reference, superpose
from ..frame.diagnostics import not_superposed, summarise
from ..frame.inputframe import fill_identities_from_prep, spread_identities_within_residues
from ..frame.rigidcore import core_for_run, shared_indices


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
    #: **この軌道の座標が既に入力 PDB の座標系にあるか。**
    #:
    #: 真なら重ね合わせをしない（剛直コアも作らない）。MD を流していない経路の
    #: ための性質で、**モードの名前ではない** — 「座標を動かした工程が無い」と
    #: いう入力についての事実である。
    #:
    #: 重ね合わせは MD の箱の座標系から入力 PDB の座標系へ戻す手続きなので、
    #: 戻す必要が無いときに走らせると 2 つの困り方をする:
    #:
    #: 1. **落ちる。** 剛直コアは主鎖重原子 12 個以上を要求する（`RigidCore`）。
    #:    小さな受容体（ペプチドなど）は検証を通るのにここで落ちる
    #:    （実測 8 個。レビュー指摘 [P2]）。
    #: 2. **何も検めていないものに合格証を出す。** 恒等変換の RMSD は 0.0 で、
    #:    それを `summarise` に通すと `GREEN`（「座標を信じてよい」）になる。
    #:    失敗し得ない手続きの合格証は、検査が無いより悪い。
    coordinates_already_restored: bool = False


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
    #: **解析した全ての run が入る。** 棄却という概念は無いので、落ちる run は
    #: 無い（計画 §5）。
    frames_by_run: dict[str, int] = field(default_factory=dict)


def run_job_dir(inputs: Any) -> Any:
    """その run のジョブディレクトリ（軌道と対応表が置かれている場所）。"""
    from pathlib import Path as _Path

    topology = getattr(inputs, "topology", None)
    return _Path(str(topology)).parent if topology else _Path(".")


def build_rigid_core(
    universe: Any,
    ligand_indices: np.ndarray,
    config: Config,
    *,
    input_frame: Any | None = None,
    anchor_positions: np.ndarray | None = None,
    receptor_chains: tuple[str, ...] = (),
    allowed_indices: set[int] | None = None,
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
        ligand_indices=ligand_indices,
        residue_names=[str(atom.resname) for atom in atoms],
        receptor_chains=receptor_chains,
        allowed_indices=allowed_indices,
        anchor_positions=anchor_positions,
        cutoff_a=config.frame.rigid_core_cutoff_a,
        backbone_only=config.frame.backbone_only,
    )


def _partner_chains(templates: Any, inputs: TrajectoryInput, config: Config) -> tuple[str, ...]:
    """相互作用の相手側に使う鎖。**脂質を出す設定なら脂質の鎖も入れる。**

    レビュー指摘 E: 受容体の鎖は `prepare_protein` のトポロジから決めるが、
    膜は `build_system` が**そのあとで**足す。だから脂質の鎖は
    `protein_chains` に入りようがなく、`exclude_lipid_interactions=false` に
    しても**相手側に一度も入っていなかった** — 軌道には残しているのに、
    POP の行が 1 つも出ない。設定の説明は「脂質接触を出力する」と書いている。

    水とイオンは軌道に残していないので、ここに出てこない
    （`frame/subset.py` が常に外す）。
    """
    chains = tuple(inputs.protein_chains)
    if config.membrane.exclude_lipid_interactions:
        return chains
    known = set(chains) | set(inputs.ligand_chains)
    extra = tuple(chain for chain in templates.lipid_chains() if chain not in known)
    if not extra:
        return chains
    from .. import jsonio

    jsonio.progress(
        "lipid_chains_included",
        run=inputs.run_id,
        chains=list(extra),
        note=(
            "脂質の鎖を相互作用の相手側に入れた"
            "（membrane.exclude_lipid_interactions=false）。"
            "膜は受容体の鎖を決めたあとに組むので、明示的に足さないと相手にならない"
        ),
    )
    return chains + extra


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
    partner_chains = _partner_chains(templates, inputs, config)
    protein_template = templates.group(partner_chains)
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
    # **戻す必要が無ければ剛直コアを作らない**（上の `coordinates_already_restored`）。
    rigid = (
        None
        if inputs.coordinates_already_restored
        else (
            core
            if core is not None
            else build_rigid_core(
                universe,
                ligand_template.parent_indices,
                config,
                input_frame=inputs.input_frame,
                anchor_positions=inputs.anchor_positions,
                receptor_chains=inputs.protein_chains,
            )
        )
    )

    # **重ね合わせてから点を拾う。** 順序を逆にすると出力座標が MD の箱の座標系に
    # なり、入力 PDB に重ねられない。だから検出には復元済みの座標を渡す。
    restored: dict[int, np.ndarray] = {}
    fits: list[float] = []
    stride = 1 if inputs.coordinates_already_restored else config.analysis.stride
    for logical, frame in enumerate(universe.trajectory[::stride]):
        if rigid is None:
            # 座標はそのまま。**フィット値も作らない** — 恒等変換の 0.0 は
            # 算術的には真だが、認識的には「測っていない」である。
            restored[logical] = frame.positions.copy()
            continue
        coordinates, fit = superpose(frame.positions, rigid.indices, rigid.reference)
        restored[logical] = coordinates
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
            identity_of = spread_identities_within_residues(universe, identity_of)
            # **入力 PDB に無い原子は調製時の所属で埋める。** 補完した重原子や
            # 水素は入力に対応が無いので、部分集合トポロジから所属を推測すると
            # 挿入コードが落ちた残基で隣を選ぶ（レビュー指摘 [P2]）。
            identity_of = fill_identities_from_prep(run_job_dir(inputs), identity_of)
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

    diagnostics = (
        not_superposed(len(restored))
        if rigid is None
        else summarise(
            fits,
            config.frame.verdict_green_a,
            config.frame.verdict_amber_a,
            min_fraction=config.frame.pocket_state_min_fraction,
        )
    )
    # **相手側に使った鎖を記録する。** 脂質接触を出す設定では脂質の鎖が増える
    # ので、成果物を見ただけで「脂質が相手だったか」が分かるようにする。
    diagnostics["partner_chains"] = list(partner_chains)
    if rigid is not None:
        diagnostics["rigid_core"] = dict(
            rigid.selection, residues=list(rigid.residues), pooled=config.frame.pooled_core
        )
    # **電荷の割り当てを記録に残す。** これが無いと「塩橋が出ない」と
    # 「塩橋が検出できない」を区別できない（`analysis/charges.py` に実測の経緯）。
    # 結合次数が知覚されなかった残基はここに名前で出る。
    diagnostics["sampling"] = {
        "source_count": len(universe.trajectory),
        "stride": stride,
        "source_indices": list(range(0, len(universe.trajectory), stride)),
        "source_interval_ps": config.md.save_interval_ps if rigid is not None else None,
        "effective_interval_ps": config.md.save_interval_ps * stride if rigid is not None else None,
    }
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
    groups = _group_observations(
        fingerprint, restored, universe, inputs, config, reference, ligand_template
    )
    contact_frames = {
        int(frame)
        for group in groups
        if group.candidate_of is None
        for series in group.series_by_run.values()
        for frame in np.flatnonzero(series)
    }
    diagnostics["qc"] = pose_qc_of(
        inputs,
        config,
        fingerprint,
        restored,
        ligand_template,
        reference,
        contact_frames=contact_frames,
    )
    # **配位子フィーチャの局所環境。** 出力列 `ligand_feature_env_smiles`。
    # どの原子かは `ligand_atom_names` で分かるが、**その原子が何に付いているか**
    # は設計で別の情報である（芳香環上の窒素と脂肪鎖上の窒素は置き換えが違う）。
    _annotate_feature_environment(groups, ligand_template)
    # **部位が持つ特徴を、観測した接触と区別して記録する。**
    # 行は「観測した接触」なので、接触として出なかった特徴の行は出ない
    # （出したら測っていない制約を主張することになる）。しかし「その部位に
    # 無い」と「この run で観測されなかった」は別なので、記録に残さないと
    # 読み手に区別が付かない（`analysis/feature_record.py` に実測の経緯）。
    diagnostics["ligand_features"] = _ligand_feature_record(groups, universe, ligand_template)
    return groups, diagnostics, fingerprint


def analyze(
    runs: list[TrajectoryInput],
    config: Config,
    *,
    md_ns_per_run: float,
) -> AnalyzeResult:
    """複数 run を解析して順位付けまで行う。

    **剛直コアは全 run に共通する入力原子から選ぶ。** run ごとに決めると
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
    # 入力座標系にある構造には重ね合わせが不要。
    shared_core = None
    if not runs[0].coordinates_already_restored:
        first_templates = load_templates(runs[0].topology)
        shared_core = build_rigid_core(
            reference_universe,
            first_templates.group(runs[0].ligand_chains).parent_indices,
            config,
            input_frame=runs[0].input_frame,
            anchor_positions=runs[0].anchor_positions,
            receptor_chains=runs[0].protein_chains,
            allowed_indices=shared_indices(runs),
        )

    merged: dict[tuple[Any, ...], GroupedObservations] = {}
    frames_by_run: dict[str, int] = {}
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
        run_core = None if shared_core is None else core_for_run(shared_core, runs[0], run)
        # **参照座標も run ごとに引き直す。** レビュー指摘 [P1]: 先頭レプリカの
        # 配列で並べた参照を品質判定にも渡していたので、保存範囲が違うレプリカの
        # 「投入ポーズからのリガンド RMSD」が 9.5404 Å と誤計算され、正常な
        # 40 フレームが棄却された（集計が 40/80 フレームになる）。
        reference_for_run = (
            run.input_frame.reference_positions() if run.input_frame is not None else reference
        )
        groups, run_diagnostics, fingerprint = analyze_trajectory(
            run, config, reference_positions=reference_for_run, core=run_core
        )
        diagnostics[run.run_id] = run_diagnostics
        # **どの run も束に入れる。** 棄却という概念は無い（計画 §5）。測った値は
        # 列に出すので、読み手はポーズが動いた run を見分けられる。
        frames_by_run[run.run_id] = fingerprint.n_frames
        versions = fingerprint.versions
        parameters = fingerprint.parameters
        n_frames += fingerprint.n_frames
        merge_into(merged, groups)

    # **観測されなかった run を 0 で埋める。** これをしないと、
    # `series_by_run` に「見えた run だけ」が入り:
    #
    #   - `occupancy` が見えた run の中だけの平均になる（**過大評価**）
    #   - `reproducibility` が 1/1 = 1.0 になる（3 レプリカ中 1 本でも「完全に再現」）
    #
    # 実測で、陰性対照の 1 位が占有率 0.870・再現性 1.0 と報告された。実際は
    # 3 本のうち 1 本でしか見えておらず、run 等重みなら約 0.29 である。
    # **実観測の行と同じものを指す候補を落とす。** 候補は run ごとに作られるので、
    # ある run で観測されなかった族が別の run では観測されていることがある
    # （`analysis/candidates.py` に実測）。統合したあとでなければ判定できない。
    kept = drop_shadowed_candidates(list(merged.values()))
    merged = {group.key: group for group in kept}

    _fill_absent_runs(merged.values(), frames_by_run)

    worst = max(
        (value["verdict"] for value in diagnostics.values() if value.get("verdict") is not None),
        key=lambda verdict: {"GREEN": 0, "AMBER": 1, "RED": 2}.get(verdict, 0),
        default=None,
    )
    ranked = rank_groups(
        list(merged.values()),
        config,
        frame_interval_ns=config.md.save_interval_ps * config.analysis.stride / 1000.0,
        md_ns_per_run=md_ns_per_run,
        frame_verdict=worst,
    )
    # **run の一覧も渡す。** 補完の判定に「対応表に裏づけられた run」を
    # 選ぶため（先頭レプリカの形式で結果が変わってはいけない）。
    # **切断の閾値を渡す。** 人工末端の印を調製と同じ基準で付けるため
    # （既定値で代用すると、閾値を変えた run で印と実際の分割が食い違う）。
    annotate(
        ranked,
        shared_core,
        diagnostics,
        runs[0],
        _chain_of,
        _element_of,
        runs,
        chain_break_a=config.prep.chain_break_a,
    )
    return AnalyzeResult(
        ranked=ranked,
        frame_diagnostics=diagnostics,
        versions=versions,
        parameters=parameters,
        n_frames=n_frames,
        frames_by_run=dict(frames_by_run),
    )


__all__ = [
    "AnalyzeResult",
    "TrajectoryInput",
    "analyze",
    "analyze_trajectory",
    "build_rigid_core",
    "summarise_directions",
]
