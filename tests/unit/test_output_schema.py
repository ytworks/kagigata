"""出力 CSV の列を凍結する。

列の並びは**インタフェース**である。AI エージェントも kagiana も、この並びと名前を
前提にパーサを書く。だから数を数えるのではなく**名前の列挙を書き写して固定**する。

ここを更新せずに列を変えられるなら、このテストは何も守っていない。列を変えるときは
`io/schema.py` と下の `FROZEN` を両方直し、数値が動くなら `ANALYSIS_VERSION` /
`RANKING_VERSION` も上げる。
"""

from __future__ import annotations

from pathlib import Path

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
    "n_runs_qc_pass",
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
    # context
    "source_mode",
    "md_ns_per_run",
    "n_poses",
    "n_replicas",
    "reference_pdb",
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


def test_claims_text_appears_in_the_protocol_document() -> None:
    """**「主張できないこと」の本文が文書とコードで同じであること。**

    `CLAIMS` は本プロダクトで最も重要な文章である。利用者は `score` を因果的に
    読むので、「これは結合自由エネルギーの測定ではない」が出力と文書の両方に
    同じ言葉で載っている必要がある。片方だけ直すと、もう片方が嘘になる。

    強調記号（`**`）と空白は無視する。文書では読みやすさのために強調を入れる。
    """
    from pathlib import Path

    from kagigata.io.schema import CLAIMS

    document = Path(__file__).resolve().parents[2] / "docs" / "protocol.md"
    assert document.exists(), f"{document} が無い"
    text = _without_emphasis(document.read_text(encoding="utf-8"))

    missing = [
        sentence
        for sentence in CLAIMS.split("。")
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
    assert written["n_points"] == 1, (
        "実際には同時に出ない 2 点を必須条件にしている"
        "（`R:113A` の観測が `R:113` の鍵に混ざっている）"
    )
    with map_path_for(Path(written["path"])).open(encoding="utf-8") as handle:
        table = list(csv.DictReader(handle))
    assert [entry["protein_resseq"] for entry in table] == ["113"]
