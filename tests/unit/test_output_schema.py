"""出力 CSV の列を凍結する。

列の並びは**インタフェース**である。AI エージェントも kagiana も、この並びと名前を
前提にパーサを書く。だから数を数えるのではなく**名前の列挙を書き写して固定**する。

ここを更新せずに列を変えられるなら、このテストは何も守っていない。列を変えるときは
`io/schema.py` と下の `FROZEN` を両方直し、数値が動くなら `ANALYSIS_VERSION` /
`RANKING_VERSION` も上げる。
"""

from __future__ import annotations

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
    "n_runs_observed",
    "n_runs_qc_pass",
    "occupancy_between_run_sd",
    "n_events_raw",
    "n_events",
    "mean_lifetime_ns",
    "median_lifetime_ns",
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
        "PosIonizable",
        "NegIonizable",
        "ZnBinder",
    )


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
