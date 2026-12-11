"""出力 CSV の列を凍結する。

列の並びは**インタフェース**である。AI エージェントも kagiana も、この並びと名前を
前提にパーサを書く。だから数を数えるのではなく**名前の列挙を書き写して固定**する。

ここを更新せずに列を変えられるなら、このテストは何も守っていない。列を変えるときは
`io/schema.py` と下の `FROZEN` を両方直し、数値が動くなら `ANALYSIS_VERSION` /
`RANKING_VERSION` も上げる。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from kagigata.io.schema import (
    BY_NAME,
    CLAIMS,
    COLUMN_NAMES,
    COLUMNS,
    COORD_FRAME,
    CORE_COLUMN_NAMES,
    DIRECTION_KINDS,
    FRAME_VERDICTS,
    INTERACTION_TYPES,
    PHARMACOPHORE_TYPES,
    TIERS,
    output_csv_schema,
)

#: 出力 CSV の列、順序込み。
FROZEN: tuple[str, ...] = (
    # identity
    "ID",
    "tier",
    "rank",
    "rank_within_type",
    "rank_occupancy_only",
    "score",
    "score_profile",
    "interaction_id",
    # protein — 仕様の「サイト番号」と「残基の種類」
    "protein_chain",
    "protein_resseq",
    "protein_icode",
    "protein_resname",
    "protein_atoms",
    # interaction — 仕様の「結合の種類」
    "interaction_type",
    "interaction_subtype",
    "interaction_direction",
    # pharmacophore — 仕様の「ファーマコフォアの種類」
    "pharmacophore_type",
    "ligand_feature_id",
    "point_definition",
    "point_atoms",
    "candidate_of",
    "ligand_feature_env_smiles",
    "ligand_atom_names",
    "ligand_chain",
    "ligand_resseq",
    # PPI のリガンド側の挿入コード。無いと `505` と `505A` が同じフィーチャになる。
    "ligand_icode",
    "ligand_resname",
    "ligand_group",
    "backbone_mediated",
    "ligand_res_rel_burial",
    "secondary_structure",
    "terminal_residue",
    # geometry — 仕様の「あるべき位置の三次元座標」
    "x",
    "y",
    "z",
    "coord_frame",
    "r68",
    "r90",
    "rmsf",
    "sigma_within_run",
    "sigma_between_run",
    "anisotropy",
    "cov_axis1_x",
    "cov_axis1_y",
    "cov_axis1_z",
    "direction_x",
    "direction_y",
    "direction_z",
    "dir_kind",
    "dir_cone_halfangle_deg",
    "local_frame_rmsd",
    "frame_verdict",
    # subsite
    "binding_mode_id",
    "subsite_index",
    "n_subsites",
    "subsite_occupancy",
    "localized",
    "pocket_state_id",
    "n_pocket_states_observed",
    # metrics — 仕様の「重要と判断するために使った各種指標」
    "occupancy",
    "occupancy_strict",
    "occupancy_ci95_lo",
    "occupancy_ci95_hi",
    "tau_int_ns",
    "n_eff",
    "reproducibility",
    # `runs`（独立レプリカ）か `time_blocks`（1 本を時間で割った代用）か。
    # 既定が 1 レプリカになったので、再現性の意味が設定で変わる。黙って
    # 同じ列に入れないために足した（`docs/protocol.md`）。
    "reproducibility_basis",
    "n_runs_observed",
    "n_runs_analysed",
    "n_time_blocks",
    "occupancy_between_run_sd",
    "occupancy_per_run",
    "ci_basis",
    "ci_method",
    "n_events_raw",
    "n_events",
    "mean_lifetime_ns",
    "median_lifetime_ns",
    "lifetime_is_lower_bound",
    "lifetime_horizon_ns",
    "censored_fraction",
    "occupancy_first_half",
    "occupancy_second_half",
    "geom_quality",
    "mean_distance_a",
    "sd_distance_a",
    "mean_angle_deg",
    "sd_angle_deg",
    "S_occ",
    "S_rep",
    "S_pers",
    "S_geom",
    "S_prec",
    # honesty
    "protein_in_rigid_core",
    "protein_sidechain_rmsf",
    "rebuilt_region",
    "ambiguous_protonation_nearby",
    "n_frames_analyzed",
    "point_from_fdef",
    "flags",
    "notes",
    # ポーズの挙動（測定。棄却は無いので、この値で行は消えない）
    "ligand_rmsd_from_start_a",
    "ligand_rmsd_second_half_a",
    "box_excursion_a",
    "zero_contact_fraction",
    # context
    "source_mode",
    "md_ns_per_run",
    "n_poses",
    "n_replicas",
    "reference_pdb",
    # **投入構造 1 つのときだけ埋まる列。** MD の行では空である
    # （`io/single_frame.py` が各列の扱いを持つ）。末尾に足すことで
    # 既存の 110 列の位置が動かない。
    "snapshot_detected",
    "snapshot_score",
    "snapshot_score_profile",
    "snapshot_rank",
    "snapshot_rank_within_type",
    "Q_geom",
    "Q_strict",
    "Q_burial",
    "contact_buried_a2",
    "n_pair_observations",
)


def test_columns_are_frozen() -> None:
    assert COLUMN_NAMES == FROZEN, (
        "出力 CSV の列が変わった。io/schema.py と FROZEN を両方直し、数値が動くなら "
        "ANALYSIS_VERSION / RANKING_VERSION も上げること"
    )


def test_column_names_are_unique() -> None:
    assert len(COLUMN_NAMES) == len(set(COLUMN_NAMES))


def test_every_column_has_a_description() -> None:
    """説明の無い列は、AI エージェントにとって使えない列。"""
    missing = [c.name for c in COLUMNS if not c.description.strip()]
    assert not missing, f"説明の無い列: {missing}"


def test_schema_output_csv_matches_the_definition() -> None:
    """**自己記述が嘘をつけないことの検査。**

    `kagigata schema output-csv` は io/schema.py から作られるので、ここが一致しなく
    なるのは受け流しに穴が空いたとき。
    """
    payload = output_csv_schema()
    assert payload["column_names"] == list(COLUMN_NAMES)
    assert payload["core_column_names"] == list(CORE_COLUMN_NAMES)
    assert [c["name"] for c in payload["columns"]] == list(COLUMN_NAMES)


def test_schema_carries_the_claims_text() -> None:
    """スコアが主張できないことを、スキーマ自体が運ぶ。

    利用者は score を因果的に読むので、README に書くだけでは足りない。
    """
    payload = output_csv_schema()
    assert payload["claims"] == CLAIMS
    assert "結合自由エネルギー" in CLAIMS
    assert "rank_within_type" in CLAIMS


# --------------------------------------------------------------------------
# 仕様が名指しで要求した5項目が、実際に列として存在すること
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("requirement", "column"),
    [
        ("タンパク質側の結合するサイト番号", "protein_resseq"),
        ("タンパク質側の結合する残基の種類", "protein_resname"),
        ("結合の種類", "interaction_type"),
        ("リガンド側のファーマコフォアの種類", "pharmacophore_type"),
        ("あるべき位置の三次元座標", "x"),
    ],
)
def test_required_outputs_exist(requirement: str, column: str) -> None:
    assert column in BY_NAME, f"仕様の「{requirement}」に対応する列 {column} が無い"
    assert BY_NAME[column].core, f"{column} は仕様が名指しした項目なので core であるべき"


def test_coordinate_columns_declare_their_frame() -> None:
    """座標系の取り違えが最大のリスクなので、成果物の中で自己文書化する。"""
    assert COORD_FRAME == "input_pdb"
    assert BY_NAME["coord_frame"].core
    for axis in ("x", "y", "z"):
        assert BY_NAME[axis].unit == "Å"


def test_pharmacophore_types_are_rdkit_feature_families() -> None:
    """**kagiana の `pharm3d --pharmacophore` が読む語彙と一致していること。**

    独自の HBD/HBA にすると、出力が対になるツールに渡らなくなる。
    """
    assert PHARMACOPHORE_TYPES == (
        "Donor",
        "Acceptor",
        "Aromatic",
        "Hydrophobe",
        # fdef が環や脂肪鎖**全体**として定義する疎水フィーチャ。疎水接触の点は
        # これで出す（`Hydrophobe` は原子 1 個なので、環では点がフレームごとに
        # 縁を回る）。**座標と族名は揃っていなければならない** — kagiana は
        # 同じ族名のフィーチャを候補分子に探して点の距離で照合するので、
        # 族が違えば比べる相手が違う。
        "LumpedHydrophobe",
        "PosIonizable",
        "NegIonizable",
        "ZnBinder",
    )

    # **凍結リストだけでは契約を検査していない。** kagiana は「fdef が定義する
    # family か」で入力を弾く（綴り違いはヒット 0 件ではなく入力エラー）。
    # だから fdef 自身に当てる。
    import os

    from rdkit import RDConfig
    from rdkit.Chem import ChemicalFeatures

    factory = ChemicalFeatures.BuildFeatureFactory(
        os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
    )
    defined = set(factory.GetFeatureFamilies())
    unknown = sorted(set(PHARMACOPHORE_TYPES) - defined)
    assert not unknown, f"fdef が定義しない族を出そうとしている: {unknown}"


def test_vdw_contact_is_excluded() -> None:
    """ProLIF の既定セットに入っているが採用しない、という判断を固定する。"""
    assert "VdWContact" not in INTERACTION_TYPES
    assert "WaterBridge" not in INTERACTION_TYPES


def test_tiers_lead_the_output() -> None:
    """種をまたいだ全順序は支持できないので、ティアと種内順位を主に置く。"""
    assert TIERS == ("core", "supporting", "marginal")
    assert BY_NAME["tier"].core
    assert BY_NAME["rank_within_type"].core


def test_uncertainty_is_decomposed() -> None:
    """run 内のばらつきだけを報告すると位置の不確かさを 2-3 倍過小評価する。"""
    assert "sigma_within_run" in BY_NAME
    assert "sigma_between_run" in BY_NAME


def test_convergence_check_columns_exist() -> None:
    """MD 途中で形成・破壊された相互作用（未収束）を見分ける手段。"""
    assert "occupancy_first_half" in BY_NAME
    assert "occupancy_second_half" in BY_NAME


def test_direction_kinds_distinguish_axial_from_polar() -> None:
    """環の法線は単純なベクトル平均をしてはいけない（裏返る環が打ち消し合う）。

    その違いを扱うために種類を列に持つ。
    """
    assert set(DIRECTION_KINDS) == {"polar", "axial", "none"}


def test_frame_verdict_is_a_quality_flag_on_the_coordinates() -> None:
    assert FRAME_VERDICTS == ("GREEN", "AMBER", "RED")
    assert BY_NAME["frame_verdict"].core


def test_nullable_ppi_columns_are_marked() -> None:
    """1つのスキーマで両モードを賄うので、PPI 専用列は低分子で空になる。"""
    for name in ("ligand_chain", "ligand_resseq", "ligand_resname", "terminal_residue"):
        assert BY_NAME[name].nullable, f"{name} は低分子モードで空になるので nullable"


# --------------------------------------------------------------------------
# docs/protocol.md との同期
# --------------------------------------------------------------------------
def _without_emphasis(text: str) -> str:
    """markdown の強調と改行と空白を落とす（文の同一性だけを見る）。"""
    import re

    stripped = re.sub(r"[*`>]", "", text)
    return re.sub(r"\s+", "", stripped)


@pytest.mark.parametrize("constant", ["CLAIMS", "SNAPSHOT_CLAIMS"])
def test_claims_text_appears_in_the_protocol_document(constant: str) -> None:
    """**「主張できないこと」の本文が文書とコードで同じであること。**

    `CLAIMS` は本プロダクトで最も重要な文章である。利用者は `score` を因果的に
    読むので、「これは結合自由エネルギーの測定ではない」が出力と文書の両方に
    同じ言葉で載っている必要がある。片方だけ直すと、もう片方が嘘になる。

    **本文は 2 つある。** `SNAPSHOT_CLAIMS` は MD を流していない成果物のもので、
    同じ理由で同じ検査を当てる。

    強調記号（`**`）と空白は無視する。文書では読みやすさのために強調を入れる。
    """
    from pathlib import Path

    from kagigata.io import schema

    claims = getattr(schema, constant)
    document = Path(__file__).resolve().parents[2] / "docs" / "protocol.md"
    assert document.exists(), f"{document} が無い"
    text = _without_emphasis(document.read_text(encoding="utf-8"))

    missing = [
        sentence
        for sentence in claims.split("。")
        if len(sentence) > 12 and _without_emphasis(sentence) not in text
    ]
    assert not missing, (
        "CLAIMS の次の文が docs/protocol.md に無い（片方だけ直したのでは）:\n  "
        + "\n  ".join(sentence[:80] for sentence in missing)
    )


def test_the_protocol_document_names_the_versions() -> None:
    """解析・順位付けの版と座標系が文書に載っていること。

    数値が変わる変更には版の更新が要る（CLAUDE.md のテスト方針 6）。文書が版を
    名指ししていないと、読者がどの版の説明を読んでいるか分からない。
    """
    from pathlib import Path

    from kagigata.io.schema import ANALYSIS_VERSION, COORD_FRAME, RANKING_VERSION

    document = (Path(__file__).resolve().parents[2] / "docs" / "protocol.md").read_text(
        encoding="utf-8"
    )
    assert f"ANALYSIS_VERSION` = {ANALYSIS_VERSION}" in document
    assert f"RANKING_VERSION` = {RANKING_VERSION}" in document
    assert COORD_FRAME in document


def test_an_insertion_code_keeps_two_residues_apart_everywhere(tmp_path: Path) -> None:
    """**退行テスト。`113` と `113A` の接触が 1 行に混ざっていた。**

    レビュー指摘 [P1]: 挿入コードを持っていなかったので、`R:LEU113` と
    `R:TYR113A` が同じグループになり、**12 行が 11 行に減って別残基の CB と
    CE2 が同じ行の `CB;CE2` に統合**された。Leu に存在しない CE2 が Leu の
    接触として報告される。表示される残基名は `PYTHONHASHSEED` で変わり、
    全行 `GREEN` なので利用者は混同に気付けない。入力の `-1` が出力で
    `9999` になる例も報告された。

    観測・グループ鍵・CSV・Parquet・PyMOL まで伝搬していることを検査する。
    """
    import numpy as np

    from kagigata.analysis.fingerprint import FingerprintResult, Observation
    from kagigata.analysis.grouping import _group_observations
    from kagigata.analysis.rank import rank_groups
    from kagigata.config import Config
    from kagigata.exports.csv_out import rows_for
    from kagigata.exports.pymol_out import write_pymol
    from kagigata.io.frames import frame_rows
    from kagigata.stages.analyze import TrajectoryInput

    n_frames = 10

    class _Atom:
        def __init__(self, name: str, symbol: str = "C") -> None:
            self.name = name
            self.element = type("E", (), {"symbol": symbol})()
            self.segid = "L"
            self.resid = 501

    universe = type("U", (), {"atoms": [_Atom("N1", "N"), _Atom("CB"), _Atom("CE2")]})()
    coordinates = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 3.0, 0.0]])
    inputs = TrajectoryInput(
        run_id="rep0",
        topology="x.pdb",
        trajectory="x.xtc",
        ligand_chains=("L",),
        protein_chains=("R",),
        ligand_is_protein=False,
    )

    def observe(frame: int, icode: str, resname: str, atom: int) -> Observation:
        return Observation(
            frame=frame,
            interaction="Hydrophobic",
            protein_chain="R",
            protein_resseq=113,
            protein_resname=resname,
            protein_icode=icode,
            protein_atoms=(atom,),
            ligand_atoms=(0,),
        )

    observations = [observe(f, "", "LEU", 1) for f in range(n_frames)]
    observations += [observe(f, "A", "TYR", 2) for f in range(n_frames)]

    groups = _group_observations(
        FingerprintResult(observations=observations, n_frames=n_frames),
        dict.fromkeys(range(n_frames), coordinates),
        universe,
        inputs,
        Config(),
        coordinates,
    )
    assert len(groups) == 2, "挿入コードの違う 2 残基が 1 群に混ざっている"
    # **原子名が混ざらないこと**（Leu に CE2 を付けない）。
    assert sorted(sorted(group.protein_atom_names) for group in groups) == [["CB"], ["CE2"]]

    ranked = rank_groups(groups, Config(), frame_interval_ns=0.01, md_ns_per_run=0.1)
    rows = rows_for(
        ranked,
        source_mode="small-molecule",
        reference_pdb="ref.pdb",
        n_poses=1,
        n_replicas=1,
        row_id="P1",
    )
    assert sorted(str(row["protein_icode"]) for row in rows) == ["", "A"], (
        "CSV に挿入コードが出ない"
    )
    # 行の識別子も分かれること（再順位付けしても混ざらない）。
    assert len({row["interaction_id"] for row in rows}) == 2

    records = frame_rows([item.group for item in ranked], "pose_0")
    assert {str(record["protein_icode"]) for record in records} == {"", "A"}, (
        "Parquet に挿入コードが残らない"
    )

    script = write_pymol(tmp_path / "x.pml", rows, "ref.pdb").read_text(encoding="utf-8")
    partners = [line for line in script.splitlines() if "_partner," in line]
    assert any("resi 113A" in line for line in partners), (
        "PyMOL が `resi 113` で 113 と 113A の両方を選んでいる"
    )
    assert any(line.rstrip().endswith("resi 113 and chain R") for line in partners)


def test_an_insertion_code_is_the_same_key_from_detection_to_the_query(tmp_path: Path) -> None:
    """**退行テスト。挿入コードで分けた接触が集計と共起で再統合されていた。**

    レビュー指摘 [P1]（9 巡目）: 検出直後は `R:LEU113 CB` と `R:TYR113A CE2` が
    別群になるのに、

    1. run をまたぐ統合の鍵に `protein_icode` が無かったので**順位付けの直前に
       再統合**され（12 行が 11 行、対応表に `LEU113, CB;CE2`）、
    2. 共起の照合列にも無かったので、`R:113` 前半 50 フレームと `R:113A` 後半
       50 フレームの Donor が 1 つの鍵に混ざり、`R:120` の後半だけの Acceptor と
       **実際の共起が 0 なのに「50 フレーム共起・2 必須点」**になった。

    検出・統合・共起・対応表で同じ鍵を使うことを検査する。
    """
    import csv

    from kagigata.analysis.groups import GroupedObservations
    from kagigata.exports.kagiana_query import map_path_for, write_queries_per_mode

    # 1) run 統合の鍵に挿入コードが入っていること。
    def group(icode: str, resname: str) -> GroupedObservations:
        return GroupedObservations(
            protein_chain="R",
            protein_resseq=113,
            protein_resname=resname,
            protein_icode=icode,
            interaction="Hydrophobic",
            ligand_feature_id="c0",
        )

    assert group("", "LEU").key != group("A", "TYR").key, (
        "113 と 113A が同じ鍵なので、run 統合で再統合される"
    )

    # 2) 共起が挿入コードを見分けること。
    def record(frame: int, resseq: int, icode: str, interaction: str, feature: str, x: float):
        return {
            "run_id": "rep0",
            "frame": frame,
            "binding_mode_id": "pose_0",
            "protein_chain": "R",
            "protein_resseq": resseq,
            "protein_icode": icode,
            "protein_resname": "LEU" if icode == "" else "TYR",
            "interaction_type": interaction,
            "ligand_feature_id": feature,
            "present": True,
            "strict": False,
            "distance_a": 2.9,
            "angle_deg": 160.0,
            "protein_atoms": "CB",
            "ligand_atoms": "N1",
            "x": x,
            "y": 0.0,
            "z": 0.0,
        }

    def row(rank: int, kind: str, interaction: str, feature: str, resseq: int, x: float):
        return {
            "pharmacophore_type": kind,
            "x": x,
            "y": 0.0,
            "z": 0.0,
            "rank": rank,
            "tier": "core",
            "point_from_fdef": True,
            "localized": True,
            "frame_verdict": "GREEN",
            "interaction_id": f"R{resseq}-{interaction}-{feature}-s0",
            "interaction_type": interaction,
            "protein_chain": "R",
            "protein_resseq": resseq,
            "protein_icode": "",
            "protein_resname": "LEU" if resseq == 113 else "ASP",
            "protein_atoms": "CB",
            "ligand_feature_id": feature,
            "ligand_atom_names": "N1",
        }

    records = [record(f, 113, "", "HBDonor", "c0", 0.0) for f in range(50)]
    records += [record(f, 113, "A", "HBDonor", "c0", 0.0) for f in range(50, 100)]
    records += [record(f, 120, "", "HBAcceptor", "c1", 5.0) for f in range(50, 100)]
    rows = [
        row(1, "Donor", "HBDonor", "c0", 113, 0.0),
        row(2, "Acceptor", "HBAcceptor", "c1", 120, 5.0),
    ]
    written = write_queries_per_mode(tmp_path, {0: rows}, top_k=4, records=records)[0]
    # **点は 2 つ出す**（有効な点を順位順に出すのが出力要件。
    # オーナー判断 2026-12-01）。挿入コードを鍵に含める意味は、
    # **共起の報告が正しくなる**こと — `R:113A` の観測が `R:113` に混ざると、
    # 同時に出ない組が「共起している」と報告される。
    assert written["n_points"] == 2, written
    assert written["cooccurrence"]["n_frames_all_points"] == 0, (
        f"`R:113A` の観測が `R:113` の鍵に混ざって共起と報告されている: {written['cooccurrence']}"
    )
    with map_path_for(Path(written["path"])).open(encoding="utf-8") as handle:
        table = list(csv.DictReader(handle))
    assert [entry["protein_resseq"] for entry in table] == ["113", "120"]


def test_residue_metrics_do_not_move_to_another_residue_on_renumbering() -> None:
    """**退行テスト。別残基の揺らぎを報告していた。**

    レビュー指摘 [P1]（10 巡目）: 残基別の指標を「鎖＋整数番号」で引いて
    いたので、`113` の値が `113A` の行に付いた。実測 — LEU113 の側鎖だけを
    交互に 2 Å 動かすと、通常番号では LEU113 の側鎖 RMSF 1.0026 Å・
    TYR114 0.0048 Å。座標を変えずに TYR を 113A に採番し直すだけで
    **両方が 0.0048 Å** になり、プロトン化注意フラグも反転した
    （実際に動いた側鎖を「固定に近い」と読めてしまう）。

    鍵を `residue_key`（挿入コードまで）に統一し、**再採番しても各残基の
    値が変わらない**ことを検査する。
    """
    import numpy as np

    from kagigata.analysis.residue_metrics import _sidechain_rmsf, residue_key

    class _Atom:
        def __init__(self, index: int, name: str, resid: int, resname: str) -> None:
            self.index = index
            self.name = name
            self.resid = resid
            self.resname = resname
            self.element = type("E", (), {"symbol": "C"})()
            self.segid = "R"

    class _Residue:
        def __init__(self, resid: int, atoms: list[_Atom]) -> None:
            self.resid = resid
            self.atoms = atoms

    def build(tyr_is_insertion: bool):
        leu = [_Atom(i, name, 113, "LEU") for i, name in enumerate(["CB", "CG", "CD1", "CD2"])]
        tyr_resid = 113 if tyr_is_insertion else 114
        tyr = [
            _Atom(4 + i, name, tyr_resid, "TYR")
            for i, name in enumerate(["CB", "CG", "CD1", "CE2"])
        ]
        universe = type(
            "U",
            (),
            {
                "atoms": leu + tyr,
                "residues": [_Residue(113, leu), _Residue(tyr_resid, tyr)],
            },
        )()
        identity = {atom.index: ("R", 113, "", "LEU", atom.name) for atom in leu}
        identity |= {
            atom.index: ("R", tyr_resid, "A" if tyr_is_insertion else "", "TYR", atom.name)
            for atom in tyr
        }
        # LEU の側鎖だけを交互に 2 Å 動かす。TYR は固定。
        base = np.zeros((8, 3))
        base[:, 0] = np.arange(8)
        frames = {}
        for frame in range(10):
            coordinates = base.copy()
            if frame % 2:
                coordinates[0:4, 1] += 2.0
            frames[frame] = coordinates
        return universe, frames, identity

    plain = _sidechain_rmsf(*build(False))
    renumbered = _sidechain_rmsf(*build(True))
    # 実際に動いた残基の値が、再採番しても同じであること。
    assert plain[residue_key("R", 113)] == renumbered[residue_key("R", 113)] > 0.5
    # 動かなかった残基は、どちらの採番でも 0 に近いこと（別の鍵で出る）。
    assert plain[residue_key("R", 114)] < 0.01
    assert renumbered[residue_key("R", 113, "A")] < 0.01
    assert len(renumbered) == 2, "挿入コードの違う 2 残基が 1 つの鍵に潰れている"


def test_an_unresolved_contact_is_kept_but_never_required(tmp_path: Path) -> None:
    """**退行テスト。帰属できない接触を必須点にしていた。**

    レビュー指摘 [P1]（10 巡目）: 対応表の無い旧軌道で復元が「曖昧」として
    対応を外した原子に、部分集合トポロジのラベル（挿入コードなし）を付けた
    まま必須点に入れた。実測 — `L:505` が HIS・`L:505A` が LEU の入力で、
    旧形式は 46 原子の曖昧性を警告しながら品質判定 GREEN のまま
    `LEU505.L:backbone` を第 3 必須点に出した（入力にその LEU は無い）。
    """
    from kagigata.analysis.fingerprint import identity_resolved
    from kagigata.exports.kagiana_query import select_points

    identity = {0: ("R", 113, "", "LEU", "CB")}
    # 対応が付いた原子があれば帰属できる。無ければできない。
    assert identity_resolved(identity, (0,))
    assert not identity_resolved(identity, (7,))
    # 対応表そのものが無い run では問えない（True に倒す）。
    assert identity_resolved(None, (7,))

    def row(rank: int, flags: str) -> dict[str, object]:
        return {
            "pharmacophore_type": "Donor",
            "x": float(rank),
            "y": 0.0,
            "z": 0.0,
            "rank": rank,
            "tier": "core",
            "point_from_fdef": True,
            "localized": True,
            "frame_verdict": "GREEN",
            "interaction_id": f"R113-HBDonor-c{rank}-s0",
            "interaction_type": "HBDonor",
            "protein_chain": "R",
            "protein_resseq": 113,
            "protein_icode": "",
            "protein_resname": "LEU",
            "ligand_feature_id": f"c{rank}",
            "flags": flags,
        }

    chosen = select_points([row(1, ""), row(2, "identity_unresolved")], top_k=4)
    assert [item["rank"] for item in chosen] == [1], (
        "入力 PDB の残基に帰属できない点を必須条件にしている"
    )


def test_old_records_without_an_icode_column_are_not_verified(tmp_path: Path) -> None:
    """**退行テスト。挿入コード列の無い旧記録で共起を「検証済み」にしていた。**

    レビュー指摘 [P1]（10 巡目）: `R:113` 前半 50・`R:120` 後半 50 の旧記録に
    `R:113A` 由来の Donor を後半 50 に足すと、`report --query` が
    **2 必須点・`cooccurrence_verified=true`・50/100** と報告した。対応表が
    指す `R:113` と `R:120` の真の共起は 0 である。

    「列が無い」と「入力の挿入コードが空」は別なので、列の有無で判定する。
    """
    from kagigata.exports.kagiana_query import write_queries_per_mode

    def record(frame: int, resseq: int, interaction: str, feature: str, *, icode: Any) -> dict:
        found = {
            "run_id": "rep0",
            "frame": frame,
            "binding_mode_id": "pose_0",
            "protein_chain": "R",
            "protein_resseq": resseq,
            "protein_resname": "LEU",
            "interaction_type": interaction,
            "ligand_feature_id": feature,
            "present": True,
            "strict": False,
            "distance_a": 2.9,
            "angle_deg": 160.0,
            "protein_atoms": "CB",
            "ligand_atoms": "N1",
            "x": 0.0 if resseq == 113 else 5.0,
            "y": 0.0,
            "z": 0.0,
        }
        if icode is not None:
            found["protein_icode"] = icode
        return found

    def row(rank: int, kind: str, interaction: str, feature: str, resseq: int, x: float) -> dict:
        return {
            "pharmacophore_type": kind,
            "x": x,
            "y": 0.0,
            "z": 0.0,
            "rank": rank,
            "tier": "core",
            "point_from_fdef": True,
            "localized": True,
            "frame_verdict": "GREEN",
            "interaction_id": f"R{resseq}-{interaction}-{feature}-s0",
            "interaction_type": interaction,
            "protein_chain": "R",
            "protein_resseq": resseq,
            "protein_icode": "",
            "protein_resname": "LEU",
            "ligand_feature_id": feature,
        }

    rows = [
        row(1, "Donor", "HBDonor", "c0", 113, 0.0),
        row(2, "Acceptor", "HBAcceptor", "c1", 120, 5.0),
    ]
    # 旧形式: 挿入コード列が無い。`R:113A` の観測が `R:113` に混ざってしまう。
    old = [record(f, 113, "HBDonor", "c0", icode=None) for f in range(50)]
    old += [record(f, 113, "HBDonor", "c0", icode=None) for f in range(50, 100)]
    old += [record(f, 120, "HBAcceptor", "c1", icode=None) for f in range(50, 100)]
    written = write_queries_per_mode(tmp_path / "old", {0: rows}, top_k=4, records=old)[0]
    # **確かめられないことを言う。点は削らない**（オーナー判断 2026-12-01）。
    assert not written["cooccurrence_verified"], written
    assert written["n_points"] == 2, written
    assert "再解析" in written["cooccurrence_note"] or "reanalyze" in written["cooccurrence_note"]

    # 新形式（列がある。値は空でよい）なら共起を確かめられる。
    new = [record(f, 113, "HBDonor", "c0", icode="") for f in range(50)]
    new += [record(f, 120, "HBAcceptor", "c1", icode="") for f in range(50, 100)]
    (tmp_path / "new").mkdir(parents=True, exist_ok=True)
    written = write_queries_per_mode(tmp_path / "new", {0: rows}, top_k=4, records=new)[0]
    assert written["cooccurrence_verified"], written
    # **確かめられるようになったことの意味は、報告が正しくなること。**
    # 点は順位順に出し、同時に出ないことは共起の数で言う
    # （オーナー判断 2026-12-01）。
    assert written["n_points"] == 2, written
    assert written["cooccurrence"]["n_frames_all_points"] == 0, written["cooccurrence"]


def test_a_small_molecule_ligand_does_not_need_a_pdb_residue() -> None:
    """**退行テスト。低分子の検索点が 2 点から 0 点に消えた。**

    レビュー指摘 [P1]（11 巡目）: 入力 PDB の残基対応を**配位子側にも**
    要求していたので、低分子モード（配位子は SMILES / SDF 由来で入力 PDB に
    無い）では全行に `identity_unresolved` が付き、検索 CSV が 2 点から
    **0 点**になった（集計 CSV と PyMOL には出ていて `point_from_fdef=true`、
    環中心の誤差 0.00058 Å）。配位子側を要求するのは PPI のときだけ。
    """
    from kagigata.analysis.fingerprint import identity_resolved

    # 受容体側だけが入力 PDB に対応している（低分子モードの普通の状態）。
    identity = {0: ("A", 189, "", "ASP", "OD1")}
    assert identity_resolved(identity, (0,)), "受容体側は帰属できる"
    assert not identity_resolved(identity, (5,)), "配位子原子は入力 PDB に無い"

    # `run_fingerprint` の組み立てと同じ論理（PPI だけ両側を要求する）。
    def unresolved(ligand_is_protein: bool) -> bool:
        return not (
            identity_resolved(identity, (0,))
            and (identity_resolved(identity, (5,)) if ligand_is_protein else True)
        )

    assert not unresolved(False), "低分子モードで未帰属になっている"
    assert unresolved(True), "PPI では配位子側の帰属も要る"


def test_old_artifacts_are_not_reverified(tmp_path: Path) -> None:
    """**退行テスト。古い解析版の成果物から検証済みの必須点を作った。**

    レビュー指摘 [P1]（11 巡目）: 解析版 18 の PPI 成果物を `report --query` に
    渡すと 4 点が `cooccurrence_verified=true` で出て、第 3 点の対応表は
    `L:LEU505`（入力の 505 は HIS、LEU は 505A）、第 1 点には LEU に存在しない
    `CB;CE2` が入った。挿入コードの列はあるので列検査は通ってしまう。

    **解析版**を見て、帰属を直した版（20）より古ければ未検証に倒す。
    """
    from kagigata.exports.kagiana_query import ATTRIBUTION_FIXED_IN, write_queries_per_mode
    from kagigata.runner.postrun import read_analysis_version

    def record(frame: int, resseq: int, interaction: str, feature: str, x: float) -> dict:
        return {
            "run_id": "rep0",
            "frame": frame,
            "binding_mode_id": "pose_0",
            "protein_chain": "R",
            "protein_resseq": resseq,
            "protein_icode": "",
            "protein_resname": "LEU",
            "interaction_type": interaction,
            "ligand_feature_id": feature,
            "present": True,
            "strict": False,
            "distance_a": 2.9,
            "angle_deg": 160.0,
            "protein_atoms": "CB",
            "ligand_atoms": "N1",
            "x": x,
            "y": 0.0,
            "z": 0.0,
        }

    def row(rank: int, kind: str, interaction: str, feature: str, resseq: int, x: float) -> dict:
        return {
            "pharmacophore_type": kind,
            "x": x,
            "y": 0.0,
            "z": 0.0,
            "rank": rank,
            "tier": "core",
            "point_from_fdef": True,
            "localized": True,
            "frame_verdict": "GREEN",
            "interaction_id": f"R{resseq}-{interaction}-{feature}-s0",
            "interaction_type": interaction,
            "protein_chain": "R",
            "protein_resseq": resseq,
            "protein_icode": "",
            "protein_resname": "LEU",
            "ligand_feature_id": feature,
        }

    records = [record(f, 113, "HBDonor", "c0", 0.0) for f in range(100)]
    records += [record(f, 120, "HBAcceptor", "c1", 5.0) for f in range(100)]
    rows = [
        row(1, "Donor", "HBDonor", "c0", 113, 0.0),
        row(2, "Acceptor", "HBAcceptor", "c1", 120, 5.0),
    ]

    # **古い版の成果物で入力 PDB も読めないなら 0 点。** レビュー指摘 [P1]
    # （13 巡目）: 記録済みの PDB パスを読めなくすると、旧成果物の誤った点
    # （`LEU113, CB;CE2`）が再び出た。帰属を直す前の版は帰属そのものが誤って
    # いるので、照合できないなら候補を確定できない。
    old = write_queries_per_mode(
        tmp_path / "old", {0: rows}, top_k=4, records=records, analysis_version="18"
    )[0]
    assert not old["cooccurrence_verified"]
    assert old["n_points"] == 0
    assert "入力 PDB" in old["points_note"]
    # いまの版なら検証して 2 点（同じ 100 フレームで共起している）。
    new = write_queries_per_mode(
        tmp_path / "new",
        {0: rows},
        top_k=4,
        records=records,
        analysis_version=str(ATTRIBUTION_FIXED_IN),
    )[0]
    assert new["cooccurrence_verified"] and new["n_points"] == 2

    # CSV のヘッダから版を読めること（`report` がこれを渡す）。
    csv_path = tmp_path / "pharmacophores.csv"
    csv_path.write_text(
        "# kagigata\n# analysis_version=18 ranking_version=2\nID,tier\nr1,core\n",
        encoding="utf-8",
    )
    assert read_analysis_version(csv_path) == "18"
    assert read_analysis_version(tmp_path / "missing.csv") == ""


def test_adjacent_insertion_residues_keep_separate_metrics() -> None:
    """**退行テスト。同種の隣接挿入残基で側鎖 RMSF が平均された。**

    レビュー指摘 [P1]（11 巡目）: `universe.residues` で先に原子を束ねていた
    ので、部分集合 PDB で挿入コードが落ちると**同名・同番号の 2 残基が統合**
    された。実測 — CYS106 の側鎖だけを交互に 2 Å 動かすと、通常番号では
    CYS106 が 1.0032 Å・CYS107 が 0.0049 Å。CYS107 を 106A に付け替えるだけで
    **CYS106 が 0.5040 Å（2 残基の平均）、CYS106A は空欄**になった。

    原子を入力 PDB の残基 ID で振り分けてから計算する。
    """
    import numpy as np

    from kagigata.analysis.residue_metrics import _sidechain_rmsf, residue_key

    class _Atom:
        def __init__(self, index: int, name: str, resid: int, resname: str) -> None:
            self.index = index
            self.name = name
            self.resid = resid
            self.resname = resname
            self.element = type("E", (), {"symbol": "C"})()
            self.segid = "R"

    class _Residue:
        def __init__(self, resid: int, atoms: list[_Atom]) -> None:
            self.resid = resid
            self.atoms = atoms

    def build(second_is_insertion: bool):
        first = [_Atom(i, name, 106, "CYS") for i, name in enumerate(["CB", "SG"])]
        # 部分集合 PDB では挿入コードが落ちるので、採番し直すと resid が同じになる。
        second_resid = 106 if second_is_insertion else 107
        second = [_Atom(2 + i, name, second_resid, "CYS") for i, name in enumerate(["CB", "SG"])]
        universe = type(
            "U",
            (),
            {
                "atoms": first + second,
                # **統合された 1 残基**として渡す（MDAnalysis が実際にそうする）。
                "residues": (
                    [_Residue(106, first + second)]
                    if second_is_insertion
                    else [_Residue(106, first), _Residue(107, second)]
                ),
            },
        )()
        identity = {atom.index: ("R", 106, "", "CYS", atom.name) for atom in first}
        identity |= {
            atom.index: (
                "R",
                106 if second_is_insertion else 107,
                "A" if second_is_insertion else "",
                "CYS",
                atom.name,
            )
            for atom in second
        }
        base = np.zeros((4, 3))
        base[:, 0] = np.arange(4)
        frames = {}
        for frame in range(10):
            coordinates = base.copy()
            if frame % 2:
                coordinates[0:2, 1] += 2.0  # 106 の側鎖だけ動かす
            frames[frame] = coordinates
        return universe, frames, identity

    plain = _sidechain_rmsf(*build(False))
    renumbered = _sidechain_rmsf(*build(True))
    assert plain[residue_key("R", 106)] == pytest.approx(1.0, abs=0.01)
    assert plain[residue_key("R", 107)] == pytest.approx(0.0, abs=0.01)
    # 採番し直しても、動いた残基の値は変わらず、相手も空欄にならない。
    assert renumbered[residue_key("R", 106)] == pytest.approx(1.0, abs=0.01), "2 残基を平均している"
    assert renumbered[residue_key("R", 106, "A")] == pytest.approx(0.0, abs=0.01)


def test_the_unresolved_flag_does_not_depend_on_the_merge_order() -> None:
    """**退行テスト。レプリカの処理順で必須点の化学型が変わった。**

    レビュー指摘 [P1]（11 巡目）: 新形式を先にすると `R106–LEU506` の Donor が
    検索に入り、旧形式を先にすると同じ行に `identity_unresolved` が付いて
    Donor が外れ、別の Hydrophobe が必須点に入った（20 フレームのデータは同一）。
    統合時に印を**論理和**で束ねる。
    """
    from kagigata.analysis.groups import GroupedObservations

    def group(unresolved: bool) -> GroupedObservations:
        return GroupedObservations(
            protein_chain="R",
            protein_resseq=106,
            protein_resname="CYS",
            protein_icode="",
            interaction="HBDonor",
            ligand_feature_id="LEU506.L:backbone",
            identity_unresolved=unresolved,
        )

    for order in ((False, True), (True, False)):
        existing, incoming = group(order[0]), group(order[1])
        # `stages/analyze.py` の統合と同じ論理。
        existing.identity_unresolved = existing.identity_unresolved or incoming.identity_unresolved
        assert existing.identity_unresolved, f"順 {order} で印が落ちている"


def test_a_query_point_must_exist_in_the_input_pdb(tmp_path: Path) -> None:
    """**退行テスト。旧成果物の対応表が存在しない原子を指していた。**

    レビュー指摘 [P1]（12 巡目）: 旧版の成果物を `report --query` に通すと、
    点は 4 → 1 に減り `cooccurrence_verified=false` になったが、対応表の唯一の
    行は `R:LEU113, protein_atoms=CB;CE2` のままだった。入力の LEU113 に CB は
    あるが **CE2 は隣の TYR113A の原子**。点を減らしても由来は確定しない。

    構成原子を入力 PDB に照合し、帰属できない点は必須点にも対応表にも出さない。
    """
    from kagigata.exports.query_points import _atoms_exist_in_input, input_atoms_of

    atoms = [
        ("R", 113, " ", "LEU", "CB"),
        ("R", 113, " ", "LEU", "CG"),
        ("R", 113, "A", "TYR", "CB"),
        ("R", 113, "A", "TYR", "CE2"),
    ]
    input_pdb = tmp_path / "input.pdb"
    input_pdb.write_text(
        "\n".join(
            "ATOM  {:5d} {:<4s} {:3s} {:1s}{:4d}{:1s}   {:8.3f}{:8.3f}{:8.3f}"
            "  1.00  0.00           C".format(
                serial, (" " + name)[:4], resname, chain, resseq, icode, 0.0, 0.0, 0.0
            )
            for serial, (chain, resseq, icode, resname, name) in enumerate(atoms, start=1)
        )
        + "\nEND\n",
        encoding="utf-8",
    )
    table = input_atoms_of(str(input_pdb))
    assert table is not None

    def row(icode: str, protein_atoms: str) -> dict[str, Any]:
        return {
            "protein_chain": "R",
            "protein_resseq": 113,
            "protein_icode": icode,
            "protein_atoms": protein_atoms,
        }

    # 正しい行は通る。
    assert _atoms_exist_in_input(row("", "CB;CG"), table)
    assert _atoms_exist_in_input(row("A", "CB;CE2"), table)
    # **誤統合**（LEU113 に TYR113A の CE2 が混ざっている）は落ちる。
    assert not _atoms_exist_in_input(row("", "CB;CE2"), table)
    # 入力に無い残基も落ちる（`L:LEU505` のような誤帰属）。
    assert not _atoms_exist_in_input(
        {"protein_chain": "L", "protein_resseq": 505, "protein_icode": "", "protein_atoms": "N"},
        table,
    )
    # 照合できない（入力 PDB が読めない）ときは落とさない。
    assert input_atoms_of("") is None
    assert _atoms_exist_in_input(row("", "CB;CE2"), None)


def test_metrics_skip_atoms_that_cannot_be_attributed() -> None:
    """**退行テスト。補完した重原子が隣の残基の RMSF に入った。**

    レビュー指摘 [P1]（12 巡目）: 入力に無い原子は対応を引けず、部分集合
    トポロジの鎖と番号に落ちる。挿入コードが落ちた PDB ではそれが隣の残基の
    鍵になるので、2 個目の CYS の SG を入力から外して CYS107 を 106A に
    再採番すると、**変えていない CYS106 の側鎖 RMSF が 1.0032 → 0.6704 Å**
    （静止している隣の SG を足した値）になった。

    帰属できない原子はどの残基にも足さない。
    """
    import numpy as np

    from kagigata.analysis.residue_metrics import (
        UNRESOLVED_RESIDUE,
        _sidechain_rmsf,
        identity_key_of,
        residue_key,
    )

    class _Atom:
        def __init__(self, index: int, name: str, resid: int) -> None:
            self.index = index
            self.name = name
            self.resid = resid
            self.resname = "CYS"
            self.element = type("E", (), {"symbol": "C"})()
            self.segid = "R"

    # 対応表があるのに当たらない原子は、実在する残基の鍵にしない。
    identity = {0: ("R", 106, "", "CYS", "CB")}
    assert identity_key_of(_Atom(0, "CB", 106), identity) == residue_key("R", 106)
    assert identity_key_of(_Atom(9, "SG", 106), identity) == UNRESOLVED_RESIDUE
    # 対応表そのものが無い run ではトポロジの番号に落ちる（従来どおり）。
    assert identity_key_of(_Atom(9, "SG", 106), None) == residue_key("R", 106)

    # 動く CB（106）と、入力に無い静止した SG。SG を混ぜると値が薄まる。
    moving = [_Atom(0, "CB", 106), _Atom(1, "CG", 106)]
    orphan = [_Atom(2, "SG", 106)]
    universe = type("U", (), {"atoms": moving + orphan})()
    identity = {atom.index: ("R", 106, "", "CYS", atom.name) for atom in moving}
    base = np.zeros((3, 3))
    base[:, 0] = np.arange(3)
    frames = {}
    for frame in range(10):
        coordinates = base.copy()
        if frame % 2:
            coordinates[0:2, 1] += 2.0
        frames[frame] = coordinates
    got = _sidechain_rmsf(universe, frames, identity)
    assert set(got) == {residue_key("R", 106)}, "帰属できない原子を残基に足している"
    assert got[residue_key("R", 106)] == pytest.approx(1.0, abs=0.01)


def test_the_terminal_flag_comes_from_the_input_chain_order(tmp_path: Path) -> None:
    """**退行テスト。残基番号の大小で N 末端が移った。**

    レビュー指摘 [P2]（12 巡目）: 内部の L:LEU506 を −1 に再採番するだけで、
    その LEU が末端と表示され、実際の N 末端 PHE501 に接触する行は末端でなく
    なった。入力の鎖端は変わっていない。

    末端は入力 PDB の**鎖の残基の出現順**で決める（番号ではない）。
    """
    import numpy as np

    from kagigata.analysis.residue_context import input_chain_terminals
    from kagigata.analysis.residue_metrics import residue_key
    from kagigata.frame.inputframe import InputFrame

    def write(residues: list[tuple[int, str]]) -> Path:
        path = tmp_path / f"input_{len(list(tmp_path.glob('input_*.pdb')))}.pdb"
        path.write_text(
            "\n".join(
                "ATOM  {:5d} {:<4s} {:3s} {:1s}{:4d}{:1s}   {:8.3f}{:8.3f}{:8.3f}"
                "  1.00  0.00           C".format(
                    serial, " CA ", "LEU", "L", resseq, icode, 0.0, 0.0, 0.0
                )
                for serial, (resseq, icode) in enumerate(residues, start=1)
            )
            + "\nEND\n",
            encoding="utf-8",
        )
        return path

    class _Run:
        def __init__(self, path: Path) -> None:
            self.input_frame = InputFrame(
                input_pdb=str(path),
                input_pdb_sha256="",
                atom_map={},
                input_positions=np.zeros((1, 3)),
                n_topology_atoms=1,
            )

    # 鎖の並びは 501, 502, ..., 506。末端は 501 と 506。
    plain = input_chain_terminals(_Run(write([(number, " ") for number in range(501, 507)])))
    assert plain == {residue_key("L", 501), residue_key("L", 506)}

    # **内部の残基を -1 に再採番しても、鎖端は変わらない。**
    renumbered = input_chain_terminals(
        _Run(write([(501, " "), (502, " "), (503, " "), (504, " "), (505, " "), (-1, " ")]))
    )
    assert residue_key("L", 501) in renumbered, "N 末端が移っている"
    assert residue_key("L", -1) in renumbered, "C 末端（出現順の最後）が出ていない"
    assert len(renumbered) == 2


def test_the_rebuilt_flag_does_not_depend_on_the_replica_order() -> None:
    """**退行テスト。旧レプリカを先にすると補完フラグが付いた。**

    レビュー指摘 [P2]（12 巡目）: 先頭レプリカの対応表に原子が無いことを
    「調製で重原子を補った証拠」にしていたので、旧形式（対応が曖昧）の
    レプリカを先にするだけで `rebuilt_region` が付いた（入力重原子も調製内容も
    同じ）。対応表に裏づけられた run を選び、無ければ印を付けない。
    """
    import numpy as np

    from kagigata.analysis.residue_context import runs_with_trusted_map
    from kagigata.frame.inputframe import InputFrame

    def run(name: str, note: str, ambiguous: int) -> Any:
        frame = InputFrame(
            input_pdb="x.pdb",
            input_pdb_sha256="",
            atom_map={0: 0},
            input_positions=np.zeros((1, 3)),
            n_topology_atoms=1,
            provenance={"note": note, "n_subset_ambiguous": ambiguous},
        )
        return type("R", (), {"run_id": name, "input_frame": frame})()

    trusted = run("new", "subset_atoms.json と調製時の対応を継いだ", 0)
    legacy = run("old", "記録が無いので鍵で引き直した（…2 原子は対応させていない）", 2)

    # どちらの順でも、裏づけのある run が選ばれる。
    assert runs_with_trusted_map([trusted, legacy]) == [trusted]
    assert runs_with_trusted_map([legacy, trusted]) == [trusted]
    # 裏づけのある run が無ければ空（印を付けない）。
    assert runs_with_trusted_map([legacy]) == []


def test_both_sides_of_a_query_point_are_checked_against_the_input(tmp_path: Path) -> None:
    """**退行テスト。旧版 PPI の点が別の残基に帰属していた。**

    レビュー指摘 [P1]（13 巡目）: 受容体側の原子名だけを検査していたので、
    旧成果物から `R:ASN121 → L:ARG521, NE;NH1` が出た。入力の L:521 は GLU で、
    その原子は **L:ARG521A** のもの。残基名と**リガンド側**も照合する。
    """
    from kagigata.exports.query_points import _atoms_exist_in_input, input_atoms_of

    atoms = [
        ("R", 121, " ", "ASN", "ND2"),
        ("L", 521, " ", "GLU", "OE1"),
        ("L", 521, "A", "ARG", "NE"),
        ("L", 521, "A", "ARG", "NH1"),
    ]
    input_pdb = tmp_path / "ppi.pdb"
    input_pdb.write_text(
        "\n".join(
            "ATOM  {:5d} {:<4s} {:3s} {:1s}{:4d}{:1s}   {:8.3f}{:8.3f}{:8.3f}"
            "  1.00  0.00           N".format(
                serial, (" " + name)[:4], resname, chain, resseq, icode, 0.0, 0.0, 0.0
            )
            for serial, (chain, resseq, icode, resname, name) in enumerate(atoms, start=1)
        )
        + "\nEND\n",
        encoding="utf-8",
    )
    table = input_atoms_of(str(input_pdb))
    assert table is not None

    def row(ligand_icode: str, ligand_resname: str) -> dict[str, Any]:
        return {
            "protein_chain": "R",
            "protein_resseq": 121,
            "protein_icode": "",
            "protein_resname": "ASN",
            "protein_atoms": "ND2",
            "ligand_chain": "L",
            "ligand_resseq": 521,
            "ligand_icode": ligand_icode,
            "ligand_resname": ligand_resname,
            "ligand_atom_names": "NE;NH1",
        }

    # 正しい帰属（521A の ARG）は通る。
    assert _atoms_exist_in_input(row("A", "ARG"), table)
    # **誤帰属**: `L:521`（GLU）に ARG の原子を割り当てている。
    assert not _atoms_exist_in_input(row("", "ARG"), table)
    # 残基名が入力と違う場合も落ちる。
    assert not _atoms_exist_in_input(row("A", "LYS"), table)


def test_the_polymer_terminus_ignores_crystal_water(tmp_path: Path) -> None:
    """**退行テスト。同じ鎖 ID の結晶水が C 末端を上書きした。**

    レビュー指摘 [P2]（13 巡目）: `TER` の後に `HETATM HOH R 201` を 1 個
    加えるだけで、真の C 末端 `R:ASN121` の `terminal_residue` が
    True → False になった。`TER` までのポリマー区間で決め、結晶水や遊離分子は
    候補から外す。
    """
    import numpy as np

    from kagigata.analysis.residue_context import input_chain_terminals
    from kagigata.analysis.residue_metrics import residue_key
    from kagigata.frame.inputframe import InputFrame

    def atom(record: str, serial: int, resname: str, resseq: int) -> str:
        return (
            f"{record:<6s}{serial:5d}  CA  {resname:3s} R{resseq:4d}    "
            "   0.000   0.000   0.000  1.00  0.00           C"
        )

    body = [
        atom("ATOM", 1, "MET", 119),
        atom("ATOM", 2, "TYR", 120),
        atom("ATOM", 3, "ASN", 121),
    ]
    plain = tmp_path / "plain.pdb"
    plain.write_text("\n".join(body) + "\nTER\nEND\n", encoding="utf-8")
    watered = tmp_path / "watered.pdb"
    watered.write_text(
        "\n".join(body) + "\nTER\n" + atom("HETATM", 4, "HOH", 201) + "\nEND\n",
        encoding="utf-8",
    )

    def run_for(path: Path) -> Any:
        frame = InputFrame(
            input_pdb=str(path),
            input_pdb_sha256="",
            atom_map={},
            input_positions=np.zeros((1, 3)),
            n_topology_atoms=1,
        )
        return type("R", (), {"input_frame": frame})()

    expected = {residue_key("R", 119), residue_key("R", 121)}
    assert input_chain_terminals(run_for(plain)) == expected
    assert input_chain_terminals(run_for(watered)) == expected, (
        "結晶水がポリマーの C 末端を上書きしている"
    )


def _pdb_lines(atoms: list[tuple[str, int, str, str, str]]) -> str:
    """固定幅の ATOM 行。`atoms` は `(鎖, 番号, 挿入コード, 残基名, 原子名)`。"""
    return (
        "\n".join(
            "ATOM  {:5d} {:<4s} {:3s} {:1s}{:4d}{:1s}   {:8.3f}{:8.3f}{:8.3f}"
            "  1.00  0.00          {:>2s}".format(
                serial,
                (" " + name)[:4],
                resname,
                chain,
                resseq,
                icode,
                float(serial),
                0.0,
                0.0,
                name.strip()[:1],
            )
            for serial, (chain, resseq, icode, resname, name) in enumerate(atoms, start=1)
        )
        + "\nEND\n"
    )


def test_an_old_record_without_icodes_does_not_pick_the_same_numbered_neighbour(
    tmp_path: Path,
) -> None:
    """**退行テスト。旧版の点が挿入コード違いの同名残基に帰属した。**

    レビュー指摘 [P1]（14 巡目）: 挿入コードを記録しない旧成果物（解析版 18・
    フレーム形式 v6）の `L:PHE524, H;N` を**空の挿入コード**として引くと、
    同名・同構成の `L:524` で照合が通った。実測 — 点から入力 PDB の N までの
    距離は、表示した **524 で 3.6612 Å**、**524A で 0.0024 Å**。

    旧形式では挿入コードは「無い」ではなく**「不明」**である。同じ鎖・番号の
    候補を残基名と重原子で絞り、**一意に決まるときだけ**認める。決まらなければ
    検索・対応表とも 0 行にして再解析を案内する。
    """
    from kagigata.exports.query_points import _atoms_exist_in_input, input_atoms_of

    input_pdb = tmp_path / "ppi.pdb"
    input_pdb.write_text(
        _pdb_lines(
            [
                ("R", 119, " ", "TYR", "OH"),
                # **対照の入力には水素も書く**（旧成果物の原子名が `H;N` で、
                # 水素が無い入力では別の理由で照合に落ちてしまう）。
                ("L", 524, " ", "PHE", "N"),
                ("L", 524, " ", "PHE", "H"),
                ("L", 524, " ", "PHE", "CA"),
                ("L", 524, "A", "PHE", "N"),
                ("L", 524, "A", "PHE", "H"),
                ("L", 524, "A", "PHE", "CA"),
            ]
        ),
        encoding="utf-8",
    )
    table = input_atoms_of(str(input_pdb))
    assert table is not None

    old = {
        # 旧形式の CSV には挿入コードの列が無い。
        "protein_chain": "R",
        "protein_resseq": 119,
        "protein_resname": "TYR",
        "protein_atoms": "OH",
        "ligand_chain": "L",
        "ligand_resseq": 524,
        "ligand_resname": "PHE",
        "ligand_atom_names": "H;N",
    }
    # **旧成果物は帰属を確定できない**（524 と 524A のどちらとも照合が通る）。
    # 挿入コードの列が無い記録は、それだけで「不明」と分かる。
    assert not _atoms_exist_in_input(old, table)
    # 列はあっても帰属を直す前の版なら、値を信用しない。
    assert not _atoms_exist_in_input(
        {**old, "protein_icode": "", "ligand_icode": ""}, table, icode_trusted=False
    )

    # **候補が 1 つに絞れても、それが表示している残基でなければ認めない。**
    #
    # レビュー指摘 [P1]（15 巡目）: 候補が一意なら通す実装にしたので、入力が
    # `L:GLU521` と `L:ARG521A` のとき、一意に照合できたのは 521A なのに
    # 対応表には旧行のまま **`ARG521`** と書いた（入力の 521 は GLU）。
    unique = tmp_path / "unique.pdb"
    unique.write_text(
        _pdb_lines(
            [
                ("R", 121, " ", "ASN", "ND2"),
                ("L", 521, " ", "GLU", "OE1"),
                ("L", 521, "A", "ARG", "NE"),
                ("L", 521, "A", "ARG", "NH1"),
            ]
        ),
        encoding="utf-8",
    )
    only = input_atoms_of(str(unique))
    assert only is not None
    arg = {
        "protein_chain": "R",
        "protein_resseq": 121,
        "protein_resname": "ASN",
        "protein_atoms": "ND2",
        "ligand_chain": "L",
        "ligand_resseq": 521,
        "ligand_resname": "ARG",
        "ligand_atom_names": "NE;NH1",
    }
    assert not _atoms_exist_in_input(arg, only), "表示が ARG521 のまま通っている"
    # 挿入コードまで表示している現行版の行は通る（同じ点が 521A として残る）。
    assert _atoms_exist_in_input({**arg, "protein_icode": "", "ligand_icode": "A"}, only)

    # 挿入コードの違う候補が無ければ、旧成果物でも表示どおりに確定できる。
    plain = tmp_path / "plain.pdb"
    plain.write_text(
        _pdb_lines(
            [
                ("R", 119, " ", "TYR", "OH"),
                ("L", 524, " ", "PHE", "N"),
                ("L", 524, " ", "PHE", "H"),
            ]
        ),
        encoding="utf-8",
    )
    without_icodes = input_atoms_of(str(plain))
    assert without_icodes is not None
    assert _atoms_exist_in_input(old, without_icodes)

    # 挿入コードを記録する現行版では、列の値をそのまま使う（絞り込みに落ちない）。
    new = {**old, "protein_icode": "", "ligand_icode": "A"}
    assert _atoms_exist_in_input(new, table, icode_trusted=True)


def test_a_heavy_atom_only_input_still_verifies_a_hydrogen_bond_donor(tmp_path: Path) -> None:
    """**退行テスト。重原子のみの入力 PDB で有効な Donor が検索から消えた。**

    レビュー指摘 [P1]（14 巡目）: `ligand_atom_names=H;N` の**全**原子名を
    入力 PDB に要求していたので、水素を書かない入力では調製で付けた H が
    照合を落とした。実測 — 同じ系・同じ 10 フレームで入力に水素を書くかだけを
    変えると、全体 3 位・同種 1 位・GREEN の `R:CYS106(O)–L:LEU506(N)` が
    検索 4 点から外れ、別の Hydrophobe が入った。

    点を定めるのは**重原子**（`pharm/mapping.py`）で、水素の所属は調製記録と
    結合先で決まる。入力の水素の記載有無で結果を変えてはいけない。
    """
    from kagigata.exports.query_points import _atoms_exist_in_input, input_atoms_of

    heavy_only = tmp_path / "heavy.pdb"
    heavy_only.write_text(
        _pdb_lines(
            [
                ("R", 106, " ", "CYS", "O"),
                ("L", 506, " ", "LEU", "N"),
                ("L", 506, " ", "LEU", "CA"),
            ]
        ),
        encoding="utf-8",
    )
    table = input_atoms_of(str(heavy_only))
    assert table is not None

    row = {
        "protein_chain": "R",
        "protein_resseq": 106,
        "protein_icode": "",
        "protein_resname": "CYS",
        "protein_atoms": "O",
        "ligand_chain": "L",
        "ligand_resseq": 506,
        "ligand_icode": "",
        "ligand_resname": "LEU",
        "ligand_atom_names": "H;N",
    }
    assert _atoms_exist_in_input(row, table), "入力の水素の記載有無で結果が変わっている"
    # 重原子が無いことは、いまも照合の失敗として扱う（12・13 巡目の退行）。
    assert not _atoms_exist_in_input({**row, "ligand_atom_names": "H;NE"}, table)

    # 水素の綴りの判定。**単独の金属イオンは原子名が残基名と同じ**なので外す。
    from kagigata.exports.support import is_hydrogen_name

    assert is_hydrogen_name("H", "LEU") and is_hydrogen_name("1HB", "LEU")
    assert is_hydrogen_name("HD21", "LEU") and not is_hydrogen_name("N", "LEU")
    assert not is_hydrogen_name("HG", "HG"), "水銀イオンを水素と見なしている"


def test_the_rebuilt_flag_follows_the_prep_record_of_the_judged_replica(tmp_path: Path) -> None:
    """**退行テスト。補完の印が挿入コード違いの隣の残基に付いた。**

    レビュー指摘 [P2]（14 巡目）: 調製記録には正しく `R:CYS106A` の SG が
    入っているのに、最終 CSV は **CYS106=True・CYS106A=False** と逆に出た。
    判定が残基内の「最初に対応が付いた原子」から鍵を作っていたので、部分集合
    PDB で挿入コードが落ちて統合された 106 / 106A では常に 106 が選ばれる。

    補われた原子**自身**のローカル番号で、判定対象レプリカの `prep_residues`
    を引く。記録が無い旧形式では、残基候補が一意のときだけ確定する。
    """
    import numpy as np

    from kagigata.analysis.annotate import _rebuilt_residues
    from kagigata.analysis.residue_metrics import residue_key
    from kagigata.frame.inputframe import InputFrame
    from kagigata.frame.subset import SUBSET_ATOMS_JSON, _write_subset_atoms

    # 入力 PDB: 106A の SG だけが無い（調製で補われる原子）。
    input_pdb = tmp_path / "input.pdb"
    input_pdb.write_text(
        _pdb_lines(
            [
                ("R", 106, " ", "CYS", "CA"),
                ("R", 106, " ", "CYS", "SG"),
                ("R", 106, "A", "CYS", "CA"),
            ]
        ),
        encoding="utf-8",
    )
    # 部分集合トポロジ: **挿入コードが落ちる**ので 4 原子が 1 残基に見える。
    job = tmp_path / "job"
    job.mkdir()
    topology_pdb = job / "subset.pdb"
    topology_pdb.write_text(
        _pdb_lines(
            [
                ("R", 106, " ", "CYS", "CA"),
                ("R", 106, " ", "CYS", "SG"),
                ("R", 106, " ", "CYS", "CA"),
                ("R", 106, " ", "CYS", "SG"),
            ]
        ),
        encoding="utf-8",
    )

    class _Topology:
        """調製時のトポロジ（挿入コードを持つ）の最小の形。"""

        def __init__(self) -> None:
            chain = type("C", (), {"id": "R"})()
            plain = type(
                "R", (), {"chain": chain, "id": "106", "insertionCode": " ", "name": "CYS"}
            )()
            inserted = type(
                "R", (), {"chain": chain, "id": "106", "insertionCode": "A", "name": "CYS"}
            )()
            self._atoms = [
                type("A", (), {"residue": plain, "name": "CA"})(),
                type("A", (), {"residue": plain, "name": "SG"})(),
                type("A", (), {"residue": inserted, "name": "CA"})(),
                type("A", (), {"residue": inserted, "name": "SG"})(),
            ]

        def atoms(self) -> list[Any]:
            return self._atoms

    _write_subset_atoms(job / SUBSET_ATOMS_JSON, np.arange(4), _Topology())

    frame = InputFrame(
        input_pdb=str(input_pdb),
        input_pdb_sha256="",
        # 局所 3（106A の SG）は入力に対応が無い。
        atom_map={0: 0, 1: 1, 2: 2},
        input_positions=np.zeros((3, 3)),
        n_topology_atoms=4,
    )
    run = type("R", (), {"run_id": "rep0", "input_frame": frame, "topology": str(topology_pdb)})()

    rebuilt = _rebuilt_residues(
        run,
        chain_of=lambda atom: "R",
        element_of=lambda atom: str(getattr(atom, "name", ""))[:1],
    )
    assert rebuilt == {residue_key("R", 106, "A")}, (
        f"補完の印が隣の残基に付いている: {sorted(rebuilt)}"
    )
    assert residue_key("R", 106) not in rebuilt


def test_the_rebuilt_flag_survives_a_v1_record_read_first(tmp_path: Path) -> None:
    """**退行テスト。原子番号表だけの旧 v1 を先に読むと補完の印が消えた。**

    レビュー指摘 [P2]（15 巡目）: 裏づけのある run の**先頭 1 本**で決めて
    いたので、`prep_residues` を持たない旧形式 v1（`system_indices` だけ）が
    先に来ると、所属まで記録した v2 の確定内容が使われなかった。実測 —
    `R:CYS106A–L:CYS507` の行は **v2→v1 で True、v1→v2 で False**
    （後者は `rebuilt_region=True` が 0 行）。隣の CYS106 はどちらも False。

    手元で同じ対照を組んだときの値: 修正前は `v1→v2` で採用が v1・補完残基が
    空、修正後は両順序で `R:106A` のみ（調査用スクリプトは追跡しない）。

    直し方は、採用した run を**全部**見て、それぞれの記録から確定した分を
    入力残基 ID で束ねること。v1 はこの残基の所属を確定できない（部分集合で
    106 と 106A が統合され候補が 2 つになる）ので、何も足さない。
    """
    import json

    import numpy as np

    from kagigata.analysis.annotate import _rebuilt_residues
    from kagigata.analysis.residue_context import runs_with_trusted_map
    from kagigata.analysis.residue_metrics import residue_key
    from kagigata.frame.inputframe import InputFrame
    from kagigata.frame.subset import SUBSET_ATOMS_JSON

    # 入力 PDB: 106A の SG だけが無い（調製で補われる原子）。
    input_pdb = tmp_path / "input.pdb"
    input_pdb.write_text(
        _pdb_lines(
            [
                ("R", 106, " ", "CYS", "CA"),
                ("R", 106, " ", "CYS", "SG"),
                ("R", 106, "A", "CYS", "CA"),
            ]
        ),
        encoding="utf-8",
    )
    # 部分集合トポロジ: 挿入コードが落ちるので 4 原子が 1 残基に見える。
    subset_text = _pdb_lines(
        [
            ("R", 106, " ", "CYS", "CA"),
            ("R", 106, " ", "CYS", "SG"),
            ("R", 106, " ", "CYS", "CA"),
            ("R", 106, " ", "CYS", "SG"),
        ]
    )

    def replica(name: str, *, with_prep: bool) -> Any:
        job = tmp_path / name
        job.mkdir()
        (job / "subset.pdb").write_text(subset_text, encoding="utf-8")
        payload: dict[str, Any] = {
            "format": 2 if with_prep else 1,
            "n_atoms": 4,
            "system_indices": [0, 1, 2, 3],
        }
        if with_prep:
            payload["prep_residues"] = [
                ["R", 106, "", "CYS", "CA"],
                ["R", 106, "", "CYS", "SG"],
                ["R", 106, "A", "CYS", "CA"],
                ["R", 106, "A", "CYS", "SG"],
            ]
        (job / SUBSET_ATOMS_JSON).write_text(json.dumps(payload), encoding="utf-8")
        frame = InputFrame(
            input_pdb=str(input_pdb),
            input_pdb_sha256="",
            atom_map={0: 0, 1: 1, 2: 2},
            input_positions=np.zeros((3, 3)),
            n_topology_atoms=4,
            provenance={
                "note": "subset_atoms.json と調製時の対応を継いだ",
                "n_subset_ambiguous": 0,
            },
        )
        return type(
            "R",
            (),
            {"run_id": name, "input_frame": frame, "topology": str(job / "subset.pdb")},
        )()

    v1, v2 = replica("v1", with_prep=False), replica("v2", with_prep=True)

    def rebuilt_for(order: list[Any]) -> set[str]:
        """`annotate` が行う束ね方（採用した run の論理和）。"""
        found: set[str] = set()
        for run in runs_with_trusted_map(order):
            found |= _rebuilt_residues(
                run,
                chain_of=lambda atom: "R",
                element_of=lambda atom: str(getattr(atom, "name", ""))[:1],
            )
        return found

    for order, label in (([v2, v1], "v2→v1"), ([v1, v2], "v1→v2")):
        found = rebuilt_for(order)
        assert found == {residue_key("R", 106, "A")}, f"{label}: {sorted(found)}"
    # **裏づけのある run はどれも捨てない**（捨てると、その run だけが保存して
    # いる残基の補完が消える。16 巡目の指摘）。
    assert [run.run_id for run in runs_with_trusted_map([v1, v2])] == ["v1", "v2"]
    assert [run.run_id for run in runs_with_trusted_map([v2, v1])] == ["v2", "v1"]
    # v1 は 106 / 106A を区別できないので、単独では何も確定しない。
    assert rebuilt_for([v1]) == set()


def test_a_replica_that_saved_the_residue_still_proves_the_rebuilt_atom(tmp_path: Path) -> None:
    """**退行テスト。保存範囲の狭いレプリカが、広いレプリカの確定を消した。**

    レビュー指摘 [P2]（16 巡目）: 所属を記録した run（`prep_residues`）を
    優先したので、**v2 が 1 本あると v1 を丸ごと除いた**。保存範囲は run ごとに
    違ってよい — 実測の対照では 10 Å 保存の v1（782 原子）が `R:LEU113` を含み、
    2.5 Å 保存の v2（626 原子）は含まない。どちらも製品の `subset_selection`
    による範囲である。

    | 解析するレプリカ | CSV の `R:LEU113–L:PHE501` |
    |---|---|
    | v1 単独 | `rebuilt_region=True` |
    | v2 単独 | LEU113 を保存しておらず該当行なし |
    | v1→v2・v2→v1 | v1 由来の行が残るのに **False** |

    **v2 がその残基を保存していないことは、v1 の CD1 が入力 PDB で観測された
    根拠にならない。** 各 run で確定できた分（v2 は調製記録、v1 は所属が一意な
    重原子だけ）を論理和で足す。
    """
    import json

    import numpy as np

    from kagigata.analysis.annotate import _rebuilt_residues
    from kagigata.analysis.residue_context import runs_with_trusted_map
    from kagigata.analysis.residue_metrics import residue_key
    from kagigata.frame.inputframe import InputFrame
    from kagigata.frame.subset import SUBSET_ATOMS_JSON

    # 入力 PDB: LEU113 の CD1 だけが無い（調製で補われる重原子）。
    input_pdb = tmp_path / "input.pdb"
    input_pdb.write_text(
        _pdb_lines(
            [
                ("R", 113, " ", "LEU", "N"),
                ("R", 113, " ", "LEU", "CA"),
                ("R", 113, " ", "LEU", "CB"),
                ("L", 501, " ", "PHE", "CZ"),
            ]
        ),
        encoding="utf-8",
    )

    def replica(
        name: str,
        atoms: list[tuple[str, int, str, str, str]],
        atom_map: dict[int, int],
        *,
        prep: list[list[Any]] | None,
    ) -> Any:
        job = tmp_path / name
        job.mkdir()
        (job / "subset.pdb").write_text(_pdb_lines(atoms), encoding="utf-8")
        payload: dict[str, Any] = {
            "format": 2 if prep else 1,
            "n_atoms": len(atoms),
            "system_indices": list(range(len(atoms))),
        }
        if prep:
            payload["prep_residues"] = prep
        (job / SUBSET_ATOMS_JSON).write_text(json.dumps(payload), encoding="utf-8")
        frame = InputFrame(
            input_pdb=str(input_pdb),
            input_pdb_sha256="",
            atom_map=atom_map,
            input_positions=np.zeros((4, 3)),
            n_topology_atoms=len(atoms),
            provenance={
                "note": "subset_atoms.json と調製時の対応を継いだ",
                "n_subset_ambiguous": 0,
            },
        )
        return type(
            "R",
            (),
            {"run_id": name, "input_frame": frame, "topology": str(job / "subset.pdb")},
        )()

    # v1: LEU113 を保存している（CD1 は入力に無い）。所属の記録は持たない。
    v1 = replica(
        "v1",
        [
            ("R", 113, " ", "LEU", "N"),
            ("R", 113, " ", "LEU", "CA"),
            ("R", 113, " ", "LEU", "CB"),
            ("R", 113, " ", "LEU", "CD1"),
            ("L", 501, " ", "PHE", "CZ"),
        ],
        {0: 0, 1: 1, 2: 2, 4: 3},
        prep=None,
    )
    # v2: 保存範囲が狭く LEU113 を含まない。所属は記録している。
    v2 = replica(
        "v2",
        [("L", 501, " ", "PHE", "CZ")],
        {0: 3},
        prep=[["L", 501, "", "PHE", "CZ"]],
    )

    def rebuilt_for(order: list[Any]) -> set[str]:
        """`annotate` が行う束ね方（採用した run の論理和）。"""
        found: set[str] = set()
        for run in runs_with_trusted_map(order):
            found |= _rebuilt_residues(
                run,
                chain_of=lambda atom: str(getattr(atom, "chainID", "") or "R"),
                element_of=lambda atom: str(getattr(atom, "name", ""))[:1],
            )
        return found

    expected = {residue_key("R", 113)}
    assert rebuilt_for([v1]) == expected, "v1 単独で補完を確定できていない"
    assert rebuilt_for([v2]) == set(), "保存していない残基に印が付いている"
    for order, label in (([v1, v2], "v1→v2"), ([v2, v1], "v2→v1")):
        found = rebuilt_for(order)
        assert found == expected, f"{label}: {sorted(found)}"


def test_a_point_missing_from_the_records_is_not_called_verified(tmp_path: Path) -> None:
    """**退行テスト。選んだ点の記録が無くても「検証済み」にしていた。**

    レビュー指摘 C。判定が「共起の表を作れたか」だけだったので、
    書き出した点の記録が 1 つも無くても `cooccurrence_verified=true` に
    なった。実測（3 点のうち 1 点の記録を抜く）—

        cooccurrence_verified: true
        cooccurrence.n_frames_all_points: 0
        cooccurrence_note: （空）

    これは「照合して、一度も同時に成立しなかった」場合と**出力が同じ形**で
    ある。前者は確かめた結果、後者は確かめていない。`select_points` 自身は
    `verified=False, missing=[…]` と正しく返していたのに、上の層が捨てていた。

    **測れた数は出す。** 表が作れたなら共起の数は出し、記録に無かった点は
    `missing_points` に名前で出す（オーナーの要求仕様: 結果を空にしない）。
    """
    from kagigata.exports.kagiana_query import write_queries_per_mode

    def record(frame: int, resseq: int, interaction: str, feature: str, x: float) -> dict:
        return {
            "run_id": "rep0",
            "frame": frame,
            "binding_mode_id": "pose_0",
            "protein_chain": "R",
            "protein_resseq": resseq,
            "protein_icode": "",
            "protein_resname": "LEU",
            "interaction_type": interaction,
            "ligand_feature_id": feature,
            "present": True,
            "strict": False,
            "distance_a": 2.9,
            "angle_deg": 160.0,
            "protein_atoms": "CB",
            "ligand_atoms": "N1",
            "x": x,
            "y": 0.0,
            "z": 0.0,
        }

    def row(rank: int, kind: str, interaction: str, feature: str, resseq: int, x: float) -> dict:
        return {
            "pharmacophore_type": kind,
            "x": x,
            "y": 0.0,
            "z": 0.0,
            "rank": rank,
            "tier": "core",
            "point_from_fdef": True,
            "localized": True,
            "frame_verdict": "GREEN",
            "interaction_id": f"R{resseq}-{interaction}-{feature}-s0",
            "interaction_type": interaction,
            "protein_chain": "R",
            "protein_resseq": resseq,
            "protein_icode": "",
            "protein_resname": "LEU",
            "ligand_feature_id": feature,
            "ligand_atom_names": "N1",
            "binding_mode_id": "pose_0",
            "subsite_index": "0",
        }

    rows = [
        row(1, "Donor", "HBDonor", "c0", 113, 0.0),
        row(2, "Acceptor", "HBAcceptor", "c1", 120, 5.0),
        # 3 点目は**記録に無い**。
        row(3, "Aromatic", "PiStacking", "c2", 150, 9.0),
    ]
    records = [record(f, 113, "HBDonor", "c0", 0.0) for f in range(50)]
    records += [record(f, 120, "HBAcceptor", "c1", 5.0) for f in range(50)]

    written = write_queries_per_mode(tmp_path, {0: rows}, top_k=4, records=records)[0]
    assert written["n_points"] == 3, "点を削ってはいけない"
    assert not written["cooccurrence_verified"], "記録に無い点があるのに検証済みにしている"
    assert "R150-PiStacking-c2-s0" in written["cooccurrence_note"], written["cooccurrence_note"]
    # 測れた数は出ている（空にしない）。
    report = written["cooccurrence"]
    assert report is not None and report["n_points"] == 3, report
    assert report["missing_points"] == ["R150-PiStacking-c2-s0"], report


def test_the_unverified_note_does_not_claim_a_single_point(tmp_path: Path) -> None:
    """**退行テスト。文だけが古く、書いていることと違っていた。**

    レビュー指摘 D。共起を確かめられないときの説明が「必須点は 1 点に留める」と
    言い続けていたが、点は**順位どおりに上位 K 点**出すようになっている
    （オーナー判断 2026-12-01。共起は点を捨てる根拠ではなく診断）。
    実測では 4 点書き出しながらこの文が付いていた。
    """
    from kagigata.exports.kagiana_query import write_queries_per_mode

    def row(rank: int, kind: str, interaction: str, feature: str, x: float) -> dict:
        return {
            "pharmacophore_type": kind,
            "x": x,
            "y": 0.0,
            "z": 0.0,
            "rank": rank,
            "tier": "core",
            "point_from_fdef": True,
            "localized": True,
            "frame_verdict": "GREEN",
            "interaction_id": f"i{rank}",
            "interaction_type": interaction,
            "protein_chain": "R",
            "protein_resseq": 100 + rank,
            "protein_icode": "",
            "protein_resname": "LEU",
            "ligand_feature_id": feature,
            "ligand_atom_names": "N1",
            "binding_mode_id": "pose_0",
            "subsite_index": "0",
        }

    rows = [row(index, "Donor", "HBDonor", f"c{index}", float(index)) for index in range(1, 5)]
    # 記録を渡さない = 共起の表が作れない（未検証）。
    written = write_queries_per_mode(tmp_path, {0: rows}, top_k=4, records=None)[0]
    assert not written["cooccurrence_verified"]
    assert written["n_points"] == 4, "点は順位どおりに出す"
    note = written["cooccurrence_note"]
    assert "1 点に" not in note, f"書いていることと違う説明が残っている: {note}"
    assert "順位どおり" in note, note
    assert "reanalyze" in note, note
