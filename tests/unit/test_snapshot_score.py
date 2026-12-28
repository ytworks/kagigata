"""投入構造 1 つの幾何スコア。**新しい閾値を 1 つも発明していないこと。**

`Q_geom` と `Q_strict` が使うのは `config/cutoffs.py` の出荷済みの 2 セット
（presence と strict）だけである。発明したのは重み 3 つと `Q_burial` の飽和面積で、
どれも判断であることを `docs/configuration.md` に書いてある。

**`Q_burial` を絶対面積で測るのは実測が決めた。** 相対値（その残基の露出のうち
何割を覆ったか）は順位を反転させた — クランビン ＋ ベンザミジンで、元の露出が
6.4 Å² しかない PHE13 が相対 1.0000 になり、**7 倍の 43.6 Å²** を覆われた ARG17 が
0.4265 になった。相対値が測っているのは**その残基の事前の埋没度**であって
接触の広がりではない。
"""

from __future__ import annotations

from typing import Any

import pytest

from kagigata.analysis.snapshot_score import burial_of, geometry_margin, score_of
from kagigata.config.cutoffs import PRESENCE_CUTOFFS, STRICT_CUTOFFS
from kagigata.config.schema import Config


def _config(**overrides: Any) -> Config:
    settings: dict[str, Any] = {"resources": {"gpu_ids": "6,7"}}
    if overrides:
        settings["snapshot"] = overrides
    return Config(**settings)  # type: ignore[arg-type]


# --------------------------------------------------------------------------
# Q_geom — 窓の中心度
# --------------------------------------------------------------------------
@pytest.mark.parametrize("interaction", sorted(set(PRESENCE_CUTOFFS) & set(STRICT_CUTOFFS)))
def test_the_presence_boundary_is_zero_and_the_strict_boundary_is_one(
    interaction: str,
) -> None:
    """**両端を出荷済みのカットオフで固定する。** 新しい閾値は無い。

    角度の窓を持つ種では、角度を strict の窓の中に置いてから距離で測る
    （`geometry_margin` は弱い方を採るので、角度が外にあると距離が見えない）。
    """
    presence = float(PRESENCE_CUTOFFS[interaction]["distance"])
    strict = float(STRICT_CUTOFFS[interaction]["distance"])
    angles = tuple(
        (key, (value[0] + value[1]) / 2.0)
        for key, value in STRICT_CUTOFFS[interaction].items()
        if key.endswith("angle")
    )
    inside = angles[0][1] if angles else float("nan")
    assert geometry_margin(interaction, presence, inside, angles) == pytest.approx(0.0)
    assert geometry_margin(interaction, strict, inside, angles) == pytest.approx(1.0)
    middle = (presence + strict) / 2.0
    assert geometry_margin(interaction, middle, inside, angles) == pytest.approx(0.5)


def test_deeper_than_the_strict_cutoff_saturates() -> None:
    """strict より内側は 1 で止める。**窓の中心度に「1 を超える」は無い。**"""
    assert geometry_margin("Hydrophobic", 2.0, float("nan")) == pytest.approx(1.0)


def test_outside_the_presence_cutoff_is_zero() -> None:
    assert geometry_margin("Hydrophobic", 6.0, float("nan")) == pytest.approx(0.0)


def test_the_weakest_coordinate_wins() -> None:
    """**距離と角度の弱い方を採る**（保守側）。

    距離が strict の中（余裕 1.0）でも、角度が presence の端なら 0 になる。
    """
    assert geometry_margin("HBDonor", 3.2, 130.0) == pytest.approx(0.0)
    assert geometry_margin("HBDonor", 3.5, 180.0) == pytest.approx(0.0)
    assert geometry_margin("HBDonor", 3.2, 180.0) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("interaction", "first", "second", "expected"),
    [
        ("XBDonor", ("AXD_angle", 140), ("XAR_angle", 110), 0.5),
        ("XBAcceptor", ("AXD_angle", 160), ("XAR_angle", 79), 0.0),
        ("FaceToFace", ("plane_angle", 15), ("normal_to_centroid_angle", 29), 0.5),
        ("EdgeToFace", ("plane_angle", 55), ("normal_to_centroid_angle", 10), 0.5),
    ],
)
def test_both_named_angles_are_required_and_the_weaker_one_controls_the_score(
    interaction: str,
    first: tuple[str, float],
    second: tuple[str, float],
    expected: float,
) -> None:
    distance = STRICT_CUTOFFS[interaction]["distance"]
    assert geometry_margin(interaction, distance, first[1], (first,)) is None
    assert geometry_margin(interaction, distance, first[1], (second, first)) == pytest.approx(
        expected
    )


def test_detection_folds_ring_normals_and_preserves_halogen_angles() -> None:
    """平行・直交する正六角形と直線状のハロゲン結合を、実際の検出に通す。"""
    pytest.importorskip("prolif")
    import numpy as np
    from rdkit import Chem

    from kagigata.analysis.fingerprint import run_fingerprint
    from kagigata.analysis.molecules import ChainTemplate

    def check(
        interaction: str, lig: str, left: Any, prot: str, right: Any, expected: dict[str, float]
    ) -> None:
        coords = np.vstack([left, right])
        ligand = ChainTemplate("B", Chem.MolFromSmiles(lig), np.arange(len(left)))
        protein = ChainTemplate("A", Chem.MolFromSmiles(prot), np.arange(len(left), len(coords)))
        # 既定名 UNL1 同士を同じ残基として扱わせない。
        for serial, template in enumerate((ligand, protein), start=1):
            for i, atom in enumerate(template.molecule.GetAtoms()):
                atom.SetMonomerInfo(
                    Chem.AtomPDBResidueInfo(
                        f" {atom.GetSymbol()}{i + 1:<2}",
                        residueName="UNK",
                        residueNumber=serial,
                        chainId=template.chain,
                    )
                )
        result = run_fingerprint(ligand, protein, {0: coords}, Config())
        [obs] = [o for o in result.observations if o.interaction == interaction]
        assert obs.strict and obs.angle == pytest.approx(next(iter(expected.values())))
        assert dict(obs.angles) == pytest.approx(expected)
        assert geometry_margin(interaction, obs.distance, obs.angle, obs.angles) == pytest.approx(
            1.0
        )

    aromatic = "c1ccccc1"
    theta = np.arange(6) * np.pi / 3
    ring = np.column_stack((1.4 * np.cos(theta), 1.4 * np.sin(theta), np.zeros(6)))
    for z in (-4.0, 4.0):
        offset = [0.0, 0.0, z]
        check(
            "FaceToFace",
            aromatic,
            ring,
            aromatic,
            ring[::-1] + offset,
            {"plane_angle": 0, "normal_to_centroid_angle": 0},
        )
        check(
            "EdgeToFace",
            aromatic,
            ring,
            aromatic,
            ring[:, [2, 1, 0]] + offset,
            {"plane_angle": 90, "normal_to_centroid_angle": 0},
        )
        check("PiCation", aromatic, ring, "[NH4+]", [offset], {"angle": 0})
        check("CationPi", "[NH4+]", [offset], aromatic, ring, {"angle": 0})

    donor = [[-1.9, 0.0, 0.0], [0.0, 0.0, 0.0]]
    acceptor = [[3.0, 0.0, 0.0], [3.0, 1.2, 0.0]]
    angles = {"AXD_angle": 180.0, "XAR_angle": 90.0}
    check("XBDonor", "CBr", donor, "O=C", acceptor, angles)
    check("XBAcceptor", "O=C", acceptor, "CBr", donor, angles)


def test_an_unknown_interaction_has_no_margin() -> None:
    """カットオフの表に無い種は `None`（スコアの項が 1 つ欠ける）。"""
    assert geometry_margin("VdWContact", 3.0, 180.0) is None


# --------------------------------------------------------------------------
# Q_burial — 絶対面積
# --------------------------------------------------------------------------
def test_burial_uses_the_absolute_area_not_the_fraction() -> None:
    """**実測が決めた形。** 相対値は順位を反転させた。

    PHE13（元の露出 6.4 Å² を全部覆われた）と ARG17（43.6 Å² を覆われた）で、
    絶対面積なら ARG17 が上、相対値なら PHE13 が上になる。
    """
    config = _config()
    phe = {"protein_chain": "A", "protein_resseq": "13"}
    arg = {"protein_chain": "A", "protein_resseq": "17"}
    areas = {"A:13": 6.4, "A:17": 43.6}

    phe_q, phe_area = burial_of(phe, areas, config.snapshot.burial_saturate_a2)
    arg_q, arg_area = burial_of(arg, areas, config.snapshot.burial_saturate_a2)

    assert phe_area == 6.4
    assert arg_area == 43.6
    assert arg_q is not None and phe_q is not None
    assert arg_q > phe_q, "覆った面積が 7 倍の接触が下に来てはいけない"


def test_burial_saturates_at_the_declared_area() -> None:
    config = _config()
    quality, _ = burial_of(
        {"protein_chain": "A", "protein_resseq": "1"},
        {"A:1": 400.0},
        config.snapshot.burial_saturate_a2,
    )
    assert quality == pytest.approx(1.0)


def test_a_residue_without_a_measurement_has_no_burial() -> None:
    """**推測しない。** 引けない残基は項が欠ける（0 で埋めない）。"""
    assert burial_of({"protein_chain": "A", "protein_resseq": "99"}, {}, 40.0) == (None, None)
    assert burial_of({"protein_chain": "", "protein_resseq": ""}, {"A:1": 10.0}, 40.0) == (
        None,
        None,
    )


# --------------------------------------------------------------------------
# 合成
# --------------------------------------------------------------------------
def test_the_score_is_the_weighted_mean_of_the_terms() -> None:
    config = _config()
    score = score_of({"Q_geom": 1.0, "Q_strict": 1.0, "Q_burial": 1.0}, config)
    assert score == pytest.approx(1.0)

    score = score_of({"Q_geom": 1.0, "Q_strict": 0.0, "Q_burial": 0.0}, config)
    assert score == pytest.approx(config.snapshot.w_geometry)


def test_a_missing_term_is_renormalised_not_zeroed() -> None:
    """**欠けた項を 0 で埋めない。** 測っていないものを「最低」として扱わない。

    埋めると、埋没度が引けない接触（相手残基が記録に無い）が一律に沈む。
    """
    config = _config()
    without = score_of({"Q_geom": 1.0, "Q_strict": 1.0}, config)
    zeroed = score_of({"Q_geom": 1.0, "Q_strict": 1.0, "Q_burial": 0.0}, config)

    assert without == pytest.approx(1.0)
    assert zeroed is not None and zeroed < without


def test_no_usable_term_gives_no_score() -> None:
    assert score_of({}, _config()) is None


def test_the_weights_are_configurable() -> None:
    """重みは設定可能。**使った値は `snapshot_score_version` と来歴に記録する。**"""
    config = _config(w_geometry=1.0, w_strict=0.0, w_burial=0.0)
    score = score_of({"Q_geom": 0.25, "Q_strict": 1.0, "Q_burial": 1.0}, config)
    assert score == pytest.approx(0.25)


def test_the_default_weights_sum_to_one() -> None:
    """合計 1.0 だが**検証はしない**（`Ranking` も検証していない）。既定の確認。"""
    snapshot = _config().snapshot
    assert snapshot.w_geometry + snapshot.w_strict + snapshot.w_burial == pytest.approx(1.0)
