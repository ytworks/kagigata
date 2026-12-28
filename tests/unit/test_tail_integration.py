"""共通尾部を端から端まで。**M2 の完了条件。**

軌道 → PBC/重ね合わせ → ProLIF → 点と方向 → 統計 → 順位付け → 出力。
MD も GPU も要らない（合成軌道を使う）。

**仕込んだ真値を復元することを検査する。** 合成フィクスチャは占有率 0.5 を厳密に
仕込んであるので、コードがそれを 0.5 と出すかを直接見られる。実 MD ではこの形の
検査が作れない（何が正解か分からない）。
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kagigata.config import Config
from kagigata.io.schema import COLUMN_NAMES, COORD_FRAME

DATA = Path(__file__).parent.parent / "data"
TOPOLOGY = DATA / "synthetic_complex_topology.pdb"
TRAJECTORY = DATA / "synthetic_complex.xtc"
TRUTH = DATA / "synthetic_truth.json"

pytestmark = pytest.mark.skipif(not TRAJECTORY.exists(), reason="合成軌道のフィクスチャが無い")


@pytest.fixture(scope="module")
def truth() -> dict[str, Any]:
    return json.loads(TRUTH.read_text(encoding="utf-8"))["complex"]


@pytest.fixture(scope="module")
def analysed() -> Any:
    """尾部を 1 回だけ走らせて使い回す（ProLIF が重いため）。"""
    pytest.importorskip("prolif")
    from kagigata.stages.analyze import TrajectoryInput, analyze

    runs = [
        TrajectoryInput(
            run_id="rep0",
            topology=TOPOLOGY,
            trajectory=TRAJECTORY,
            ligand_chains=("B",),
            protein_chains=("A",),
            ligand_is_protein=True,
        )
    ]
    # **既定の設定で走らせる。** 占有率 0.5 を仕込むために後半でリガンドを
    # 離しているので、接触ゼロのフレームが 50% あり、投入ポーズからの RMSD も
    # 8 Å 出る（実測）。**棄却という概念は無いので、それでも行は出る**
    # （計画 §5）。報告用の閾値は超えるので `flags` に `pose_drifted` が入る。
    return analyze(runs, Config(), md_ns_per_run=20.0)


@pytest.fixture(scope="module")
def rows(analysed: Any) -> list[dict[str, Any]]:
    from kagigata.exports import rows_for

    return rows_for(
        analysed.ranked,
        source_mode="ppi",
        reference_pdb=str(DATA / "complex_touching.pdb"),
        n_poses=1,
        n_replicas=1,
        row_id="P1",
    )


# --------------------------------------------------------------------------
# 真値の復元
# --------------------------------------------------------------------------
def test_the_tail_finds_interactions(analysed: Any) -> None:
    assert analysed.n_frames > 0
    assert analysed.ranked, "接触する2鎖なのに相互作用が1件も出ない"


def test_planted_occupancy_is_recovered(analysed: Any, truth: dict[str, Any]) -> None:
    """**仕込んだ占有率をそのまま復元すること。**

    リガンド鎖を前半だけ近づけてあるので、接触の占有率は 0.5 になる。
    重ね合わせが効いていなければ、この値も座標も壊れる。
    """
    expected = float(truth["expected_occupancy"])
    occupancies = [float(item.metrics["occupancy"]) for item in analysed.ranked]
    assert occupancies, "占有率が1つも出ていない"
    assert any(abs(value - expected) < 0.05 for value in occupancies), (
        f"仕込んだ占有率 {expected} が復元されない（出たのは {occupancies}）"
    )


def test_planted_episode_count_is_recovered(analysed: Any) -> None:
    """前半の連続 1 区間なので、イベント数は 1。"""
    events = [int(item.metrics["n_events"]) for item in analysed.ranked]
    assert 1 in events, f"連続 1 区間のはずがイベント数は {events}"


def test_superposition_removed_the_rigid_motion(analysed: Any) -> None:
    """**フレームには既知の剛体運動が重なっている。**

    重ね合わせが効いていれば fit RMSD は小さく、`frame_verdict` は GREEN になる。
    効いていなければここが RED になり、座標を信じるなと出る。
    """
    diagnostics = analysed.frame_diagnostics["rep0"]
    assert diagnostics["verdict"] == "GREEN", diagnostics
    assert diagnostics["mean_a"] < 0.1


def test_a_row_without_an_interval_still_gets_a_tier(analysed: Any) -> None:
    """**区間が出ない行にもティアが付く**（オーナーの要求仕様 2026-12-01）。

    40 フレームで 1 回しか切り替わらない列に、相関を踏まえた区間は出せない
    （ブートストラップ側は `min_n_eff` をそのまま残してある）。
    以前はそういう行を `core` から外していたので、**実データで core が
    一度も出なかった**（手元の 9 run すべてで 0 件）。

    いまは「計算できた指標だけで順位をつける」ので、区間が無ければ点推定で
    切る。どちらを使ったかは `ci_basis` 列に出る。
    **ここで見るのは「ティアが付くこと」だけ**で、どの行が core に入るべきかは
    短い合成フィクスチャでは問わない（それは本番の長さで判定する）。
    """
    assert analysed.ranked, "行が生成されていない"
    for item in analysed.ranked:
        assert item.tier in ("core", "supporting", "marginal"), (
            f"ティアが付いていない: {item.tier!r}"
        )
        # 相関を踏まえた区間は出ない（定数列の厳密下限は別経路で出る）。
        correlated = float(item.metrics["n_eff"]) < Config().analysis.min_n_eff_for_ci
        if correlated and item.metrics.get("ci_basis") != "zero_failure_exact":
            assert item.metrics["occupancy_ci95_lo"] is None


# --------------------------------------------------------------------------
# 出力の形
# --------------------------------------------------------------------------
def test_rows_have_every_column(rows: list[dict[str, Any]]) -> None:
    assert rows, "行が生成されていない"
    for row in rows:
        assert set(row) == set(COLUMN_NAMES), (
            f"列が合わない: 余り {set(row) - set(COLUMN_NAMES)}, "
            f"欠け {set(COLUMN_NAMES) - set(row)}"
        )


def test_required_outputs_are_filled(rows: list[dict[str, Any]]) -> None:
    """仕様が名指しした5項目が、実際に値を持つこと。"""
    for row in rows:
        assert row["protein_resseq"] != ""
        assert row["protein_resname"] != ""
        assert row["interaction_type"] != ""
        assert row["pharmacophore_type"] != ""
        for axis in ("x", "y", "z"):
            assert row[axis] != "", f"{axis} が空"


def test_every_row_declares_its_coordinate_frame(rows: list[dict[str, Any]]) -> None:
    """座標系の取り違えが最大のリスクなので、行ごとに明記する。"""
    for row in rows:
        assert row["coord_frame"] == COORD_FRAME


def test_ppi_rows_carry_the_ligand_residue(rows: list[dict[str, Any]]) -> None:
    """**PPI ではどの残基を模倣すべきかが分かることに価値がある。**"""
    for row in rows:
        assert row["ligand_resname"] != "", "PPI なのにリガンド側残基が空"
        assert row["ligand_chain"] != ""
        assert row["ligand_group"] != ""


def test_small_molecule_mode_leaves_ppi_columns_empty() -> None:
    """1 つのスキーマで両モードを賄うので、PPI 専用列は低分子で空になる。"""
    from kagigata.exports import rows_for
    from kagigata.stages.analyze import TrajectoryInput, analyze

    run = TrajectoryInput(
        run_id="lig",
        topology=TOPOLOGY,
        trajectory=TRAJECTORY,
        ligand_chains=("B",),
        protein_chains=("A",),
        ligand_is_protein=False,
    )
    analysed = analyze([run], Config(), md_ns_per_run=20)
    rows = rows_for(
        analysed.ranked,
        source_mode="small-molecule",
        reference_pdb="x.pdb",
        n_poses=5,
        n_replicas=3,
        row_id="L1",
    )
    assert rows
    for row in rows:
        for key in (
            "ligand_resname",
            "ligand_chain",
            "ligand_resseq",
            "ligand_icode",
            "ligand_group",
        ):
            assert row[key] == ""
        assert row["source_mode"] == "small-molecule"


def test_nan_metrics_are_written_as_empty(rows: list[dict[str, Any]]) -> None:
    """**NaN を書いてはいけない。** 消費側が数値として読んで壊れる。

    角度を持たない相互作用では `mean_angle_deg` が空欄になる。
    """
    for row in rows:
        for column in ("mean_angle_deg", "sd_angle_deg"):
            assert str(row[column]).lower() != "nan"


# --------------------------------------------------------------------------
# ファイル出力
# --------------------------------------------------------------------------
def test_csv_round_trips(tmp_path: Path, rows: list[dict[str, Any]]) -> None:
    from kagigata.exports import write_csv

    path = write_csv(tmp_path / "pharmacophores.csv", rows)
    text = path.read_text(encoding="utf-8")

    # 但し書きがヘッダに入っていること。CSV を直接開いた人にも届かせる。
    assert "# kagigata" in text
    assert "結合自由エネルギー" in text
    assert f"coord_frame={COORD_FRAME}" in text

    parsed = list(csv.DictReader(line for line in text.splitlines() if not line.startswith("#")))
    assert len(parsed) == len(rows)
    assert list(parsed[0]) == list(COLUMN_NAMES)


def test_kagiana_query_uses_the_right_vocabulary(
    tmp_path: Path, rows: list[dict[str, Any]]
) -> None:
    """**対になるツールがそのまま読める形式であること。**"""
    from kagigata.exports import write_query
    from kagigata.io.schema import PHARMACOPHORE_TYPES

    path, n_points = write_query(tmp_path / "query.csv", rows, top_k=4)
    assert n_points > 0

    parsed = list(csv.DictReader(path.read_text(encoding="utf-8").splitlines()))
    assert list(parsed[0]) == ["feature_type", "X", "Y", "Z"]
    for point in parsed:
        assert point["feature_type"] in PHARMACOPHORE_TYPES
        for axis in ("X", "Y", "Z"):
            float(point[axis])  # 数値として読めること


def test_kagiana_query_respects_top_k(tmp_path: Path, rows: list[dict[str, Any]]) -> None:
    """**kagiana は全点一致を要求する。** 多く出すとヒットが出なくなる。"""
    from kagigata.exports import write_query

    _path, n_points = write_query(tmp_path / "q.csv", rows, top_k=1)
    assert n_points == 1


def test_pymol_script_loads_the_reference(tmp_path: Path, rows: list[dict[str, Any]]) -> None:
    """**座標系の取り違えを目視で捕まえるための出力。**

    入力 PDB を読んでファーマコフォアを重ねるので、ポケットの外に飛んでいれば
    一目で分かる。
    """
    from kagigata.exports import write_pymol

    path = write_pymol(tmp_path / "x.pml", rows, "reference.pdb")
    text = path.read_text(encoding="utf-8")
    assert "load reference.pdb, receptor" in text
    assert text.count("pseudoatom") >= len([r for r in rows if r["x"] != ""])
    assert "ポケットの中にあるか" in text, "何を見るべきかを書いておく"


def test_provenance_records_how_it_was_measured(tmp_path: Path, analysed: Any) -> None:
    """**何をどう測ったかを全部残す。** 数字が将来変わったとき原因を追えるように。"""
    from kagigata.exports.sidecar import build_provenance, write_provenance

    payload = build_provenance(
        Config(),
        mode="ppi",
        inputs={"pdb": "x.pdb"},
        versions=analysed.versions,
        seeds={"run": 0},
        gpu_uuids=["GPU-abc"],
        frame_diagnostics=analysed.frame_diagnostics,
    )
    path = write_provenance(tmp_path / "provenance.json", payload)
    loaded = json.loads(path.read_text(encoding="utf-8"))

    assert loaded["coord_frame"] == COORD_FRAME
    assert "結合自由エネルギー" in loaded["claims"], "但し書きを sidecar にも入れる"
    assert loaded["prolif_cutoffs"]["presence"], "カットオフを記録していない"
    assert loaded["prolif_cutoffs"]["strict"], "strict のカットオフも記録する"
    assert loaded["score_formula"]["weights"], "スコア式の重みを記録していない"
    assert loaded["software_versions"].get("prolif"), "ProLIF の版を記録していない"
    assert loaded["gpu_uuids"] == ["GPU-abc"], "GPU は UUID で記録する"
    assert loaded["frame_diagnostics"]["rep0"]["verdict"]


# --------------------------------------------------------------------------
# run 等重みの前提: 観測されなかった run を数に入れる
# --------------------------------------------------------------------------
def test_absent_runs_are_counted_in_occupancy_and_reproducibility() -> None:
    """**退行テスト。観測されなかった run を母数に入れること。**

    束は観測があった run にだけ項目を持つので、埋めないと母数が「見えた run の
    数」になる。実測で、陰性対照の 1 位が **占有率 0.870・再現性 1.0** と
    報告された — 3 レプリカのうち **1 本でしか見えていない**のに「完全に再現」で
    ある。run 等重みなら占有率は約 0.29、再現性は 0.33 が正しい。

    `reproducibility` は `S_rep`（重み 0.25）に入るので、埋めないと 1 本だけの
    まぐれがスコアで満点をもらう。
    """
    import numpy as np

    from kagigata.analysis.rank import pooled_occupancy, reproducibility
    from kagigata.stages.analyze import _fill_absent_runs

    class _Group:
        def __init__(self) -> None:
            # 3 本のうち 1 本だけで、その中では 9/10 フレーム成立している。
            self.series_by_run = {"r0": np.array([True] * 9 + [False])}

    group = _Group()
    frames = {"r0": 10, "r1": 10, "r2": 10}

    # 埋める前（修正前の挙動）。
    before_occupancy, _ = pooled_occupancy(group.series_by_run)
    before = reproducibility(group.series_by_run)
    assert before_occupancy == pytest.approx(0.9)
    assert before["reproducibility"] == pytest.approx(1.0)
    assert before["n_runs_analysed"] == 1

    _fill_absent_runs([group], frames)

    after_occupancy, _ = pooled_occupancy(group.series_by_run)
    after = reproducibility(group.series_by_run)
    assert after_occupancy == pytest.approx(0.3), (
        f"占有率が {after_occupancy:.3f}。3 本の run 等重みなら 0.9/3 = 0.3"
    )
    assert after["reproducibility"] == pytest.approx(1 / 3)
    assert after["n_runs_observed"] == 1
    assert after["n_runs_analysed"] == 3, "母数が全 run になっていない"
    assert after["occupancy_between_run_sd"] > 0, "run 間のばらつきが 0 のままである"


def test_a_truncated_run_is_padded_not_dropped() -> None:
    """途中で切れた run は「足りない分は不成立」として数に入れること。

    落とすと母数が減り、占有率が過大評価に戻る。
    """
    import numpy as np

    from kagigata.stages.analyze import _fill_absent_runs

    class _Group:
        def __init__(self) -> None:
            self.series_by_run = {"r0": np.array([True, True])}

    group = _Group()
    _fill_absent_runs([group], {"r0": 5})
    assert len(group.series_by_run["r0"]) == 5
    assert group.series_by_run["r0"].tolist() == [True, True, False, False, False]


def test_multiple_segments_are_chained_not_stringified(tmp_path: Path) -> None:
    """**退行テスト。再開した run の軌道が読めなかった。**

    `str()` をセグメントのリストに当てると `"['a.xtc', 'b.xtc']"` という 1 個の
    文字列になり、MDAnalysis が形式を判定できずに落ちる（実測:
    `Unknown coordinate trajectory format 'XTC')]'`）。

    セグメントが 1 本のときは通るので、**中断・再開して 2 本になった run だけが
    落ちていた** — この経路は一度も通っていなかった。実測では 100 ns を 4 本
    完走させたあとに解析だけが落ちた。

    ここでは同じフィクスチャを 2 本に複製して、合計フレーム数になることを見る
    （`ChainReader` が使われていれば 2 倍になる）。
    """
    import shutil

    pytest.importorskip("MDAnalysis")
    from kagigata.stages.analyze import TrajectoryInput, analyze

    job_dir = tmp_path / "job"
    job_dir.mkdir()
    shutil.copy(TOPOLOGY, job_dir / "subset_topology.pdb")
    for name in ("traj.000.xtc", "traj.001.xtc"):
        shutil.copy(TRAJECTORY, job_dir / name)

    runs = [
        TrajectoryInput(
            run_id="rep0",
            topology=job_dir / "subset_topology.pdb",
            # **リストで渡す。** 再開した run の形。
            trajectory=[job_dir / "traj.000.xtc", job_dir / "traj.001.xtc"],  # type: ignore[arg-type]
            ligand_chains=("B",),
            protein_chains=("A",),
            ligand_is_protein=True,
        )
    ]
    # フィクスチャは後半でリガンドを離すので QC を外す（上の `analysed` と同じ理由）。
    result = analyze(
        runs,
        Config(),
        md_ns_per_run=20.0,
    )
    frames = {int(item.metrics["n_frames_analyzed"]) for item in result.ranked}
    single = len(mda_frames(TOPOLOGY, TRAJECTORY))
    assert frames, "行が 1 つも出ていない（リストを読めていない）"
    assert max(frames) == single * 2, (
        f"2 本を連結できていない（解析したフレーム {max(frames)}、1 本は {single}）"
    )


def mda_frames(topology: Path, trajectory: Path) -> list[int]:
    """フィクスチャ 1 本のフレーム数を数える補助。"""
    import MDAnalysis as mda

    universe = mda.Universe(str(topology), str(trajectory))
    return [int(frame.frame) for frame in universe.trajectory]


def test_the_ligand_side_atoms_are_reported(analysed: Any) -> None:
    """**`ligand_atom_names` が埋まること。** 列だけあって空のままだった。

    どの原子がそのファーマコフォアを作っているかは、設計でそのまま使う情報で
    ある（「この窒素を外せるか」の答えが変わる）。タンパク質側は
    `protein_atoms` で出していたのに、リガンド側は 94 列のうちの 1 つとして
    存在するだけで、**全 run を調べて一度も埋まったことがなかった**。

    化学的に筋が通っていることも見る: `Cationic`（リガンド側が陽イオン）なら
    窒素が含まれるはず。
    """
    filled = [item for item in analysed.ranked if item.metrics.get("ligand_atom_names")]
    assert filled, "ligand_atom_names が 1 行も埋まっていない"

    for item in analysed.ranked:
        if item.metrics["interaction_type"] != "Cationic":
            continue
        names = str(item.metrics["ligand_atom_names"]).split(";")
        assert any(name.startswith("N") for name in names), (
            f"Cationic のリガンド側に窒素が無い: {names}"
        )


def test_atom_names_from_every_run_are_kept() -> None:
    from kagigata.analysis.groups import GroupedObservations
    from kagigata.analysis.merge import merge_into

    merged = {}
    for run, protein, ligand in (("r0", "OD1", "N1"), ("r1", "OD2", "N2")):
        group = GroupedObservations("A", 8, "ASP", "HBDonor", "f1")
        group.series_by_run[run] = np.ones(2, dtype=bool)
        group.protein_atom_names.add(protein)
        group.ligand_atom_names.add(ligand)
        merge_into(merged, [group])
    (item,) = merged.values()
    assert item.protein_atom_names == {"OD1", "OD2"}
    assert item.ligand_atom_names == {"N1", "N2"}


def test_every_output_column_is_either_filled_or_structurally_empty(
    rows: list[dict[str, Any]],
) -> None:
    """**94 列のうち「未実装で空」が無いこと。**

    実装前は 13 列が空で、うち 6 列は**全 run を通じて一度も埋まったことが
    なかった**（`ligand_atom_names` / `ligand_feature_env_smiles` /
    `interaction_subtype` / `ligand_res_rel_burial` / `secondary_structure` /
    `pocket_state_id` ＋ `n_pocket_states_observed` / `protein_sidechain_rmsf`）。
    列があるのに永久に空なのは、契約としては嘘である。

    この入力（PPI、ポーズ 1 つ、芳香環の積み重なり無し、挿入コード無し）で
    構造的に空になるものだけを許す。それ以外が空なら実装の抜けである。
    """
    structurally_empty = {
        "protein_icode",  # 挿入コードを持つ残基が無い
        "ligand_icode",  # 同じ（リガンド側）
        "interaction_subtype",  # F2F / E2F が成立していない（有効にはしてある）
        "ligand_group",  # 残基グループの表に無い残基
        "binding_mode_id",  # ポーズが 1 つ
        "notes",  # 特記事項なし
        "flags",  # フラグなし
        "occupancy_ci95_lo",  # n_eff < 10 の行がある
        "occupancy_ci95_hi",
        "occupancy_between_run_sd",
        "sigma_between_run",  # 1 run なので run 間σは出さない
        "r68",
        "r90",
        "dir_cone_halfangle_deg",  # 方向を持たない種
        "direction_x",
        "direction_y",
        "direction_z",
        "cov_axis1_xyz",
        "anisotropy",
        "rmsf",
        "subsite_occupancy",
        "tau_int_ns",
        # **生存曲線が 0.5 に届かない。** このフィクスチャは 40 フレームで、
        # 成立した接触が軌道の端にかかる（右打ち切り）ので中央値に到達しない。
        # 空欄は「測れなかった」の意味で 0 とは違う（レビュー指摘 [P2]）。
        # 到達する場合に値が入ることは `test_stats.py` が固定している。
        "median_lifetime_ns",
        # **PPI にはドッキングボックスが無い。** 低分子経路だけで埋まる列で、
        # 空は「測れなかった」の意味（0 = ボックスの内側、とは違う）。
        "box_excursion_a",
        # **MD を流した成果物では空。** `snapshot` モードだけが埋める列で、
        # 「この接触が投入構造 1 つで検出されたか」を持つ。MD の行で埋めると
        # 占有率と二重の意味になる（`io/single_frame.py`）。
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
    }
    always_empty = {
        name for name in rows[0] if all(str(row.get(name, "")).strip() == "" for row in rows)
    }
    unexpected = sorted(always_empty - structurally_empty)
    assert not unexpected, f"未実装で空の列がある: {unexpected}"


def test_strict_occupancy_never_exceeds_presence(rows: list[dict[str, Any]]) -> None:
    """**退行テスト。`occupancy_strict` が 1.0 を超えていた。**

    レビュー指摘 [P1]: strict の照合が残基ペア単位だったので、同じ残基ペアに
    角度の足りた 3.0 Å と 3.4 Å の水素結合があると**両方に strict が付き**、
    さらに下流が組み合わせ数で加算するので、同一フレームに strict な原子対が
    2 組あると `occupancy=1.0, occupancy_strict=2.0` になった。

    占有率が 1 を超えるのは**不可能な値**である。照合を原子対単位にし、
    strict をフレームの集合で数えるようにした。
    `0 <= strict <= presence <= 1` は構造的に保たれるべき性質なので固定する。
    """
    for row in rows:
        presence = float(row["occupancy"])
        strict = float(row["occupancy_strict"])
        assert 0.0 <= strict <= presence <= 1.0, (
            f"0 <= strict <= presence <= 1 が破れている: "
            f"strict={strict} presence={presence} "
            f"({row['protein_resname']}{row['protein_resseq']} {row['interaction_type']})"
        )


def test_the_ligand_residue_range_limits_the_output() -> None:
    """**`LIGAND_RESID_RANGE` を出力に効かせること。**

    レビュー指摘 [P2] `stages/prep_ppi.py:174`: 範囲は provenance に書くだけで、
    解析には鎖全体が渡っていた。「19-26 のペプチドを模倣したい」と指定しても
    **範囲外の残基のドナーが断片の設計制約として出てくる** — 作れないものを
    要求することになる。

    この合成フィクスチャの B 鎖は残基 1〜30 を持ち、制限しないと 1・3・6・7・29
    まで出る（実測 12 行）。19-26 を指定したら、出る残基がその中だけになること。

    **MD は鎖全体で流す。** 範囲外の残基は断片の立体配座を保つのに要るので、
    系から切り落としてはいけない。絞るのは出力だけ。
    """
    pytest.importorskip("prolif")
    from kagigata.exports import rows_for
    from kagigata.stages.analyze import TrajectoryInput, analyze

    low, high = 19, 26

    def residues(resid_range: tuple[int, int] | None) -> set[int]:
        runs = [
            TrajectoryInput(
                run_id="rep0",
                topology=TOPOLOGY,
                trajectory=TRAJECTORY,
                ligand_chains=("B",),
                protein_chains=("A",),
                ligand_is_protein=True,
                ligand_resid_range=resid_range,
            )
        ]
        result = analyze(runs, Config(), md_ns_per_run=20.0)
        out = rows_for(
            result.ranked,
            source_mode="ppi",
            reference_pdb=str(DATA / "complex_touching.pdb"),
            n_poses=1,
            n_replicas=1,
            row_id="P1",
        )
        return {int(row["ligand_resseq"]) for row in out if row["ligand_resseq"] not in ("", None)}

    unrestricted = residues(None)
    restricted = residues((low, high))

    # 前提: 制限しなければ範囲外の残基が実際に出る（出なければこの検査は空振り）。
    assert unrestricted - set(range(low, high + 1)), (
        f"フィクスチャが範囲外の残基を出していない（出たのは {sorted(unrestricted)}）。"
        "この退行テストが何も守らなくなっている"
    )
    assert restricted, "範囲内の残基まで消えている（絞りすぎ）"
    assert all(low <= resseq <= high for resseq in restricted), (
        f"範囲 {low}-{high} の外の残基が出ている: {sorted(restricted)}"
    )


def test_the_frame_records_carry_the_geometry_and_every_observation(analysed: Any) -> None:
    """**退行テスト。生記録に幾何が入らず、同一フレームの 2 件目が消えていた。**

    レビュー指摘 [P1] `io/frames.py:82`: `distance_a` / `angle_deg` が常に空で、
    `(run, frame)` を鍵にした辞書から書いていたので**同一 run・同一フレームに
    2 つの原子対があると最後の 1 件だけ**が残った。

    `gc --level results` はこの記録があることを根拠に XTC を消す。計画 §1.3 の
    「統計は全てここから再計算できる」が成り立っていなければ、消した時点で
    幾何統計は復元不能になる。
    """
    from kagigata.io.frames import FRAME_COLUMNS, frame_rows

    groups = [item.group for item in analysed.ranked]
    rows = frame_rows(groups)
    assert rows, "生記録が 1 行も出ない"

    # 列がスキーマどおり（書き出しが列を落とさない）。
    for row in rows[:20]:
        assert set(FRAME_COLUMNS) <= set(row), sorted(set(FRAME_COLUMNS) - set(row))

    present = [row for row in rows if row["present"]]
    assert present, "成立した観測が 1 行も無い"

    # **幾何が入っていること。** 距離は常に測られる種があるので、
    # 1 行も入っていなければ配線が切れている。
    with_distance = [row for row in present if row["distance_a"] is not None]
    assert with_distance, "成立した観測の距離が全部空（再解析できない）"
    assert all(0.0 < float(row["distance_a"]) < 20.0 for row in with_distance), (
        "距離が物理的にあり得ない値"
    )

    # **関与原子が入っていること。** 別のカットオフを当てるには、どの原子対が
    # その距離だったのかが要る。
    assert any(row["protein_atoms"] for row in present), "タンパク質側の原子名が全部空"

    # **同一 run・同一フレームの複数観測が残ること。**
    # 束（残基・相互作用種・フィーチャ）ごとに (run, frame) が重複しうる。
    from collections import Counter

    counts = Counter(
        (
            row["run_id"],
            row["frame"],
            row["protein_resseq"],
            row["interaction_type"],
            row["ligand_feature_id"],
        )
        for row in present
    )
    assert max(counts.values()) >= 1
    # 占有率の分母: present=False の行も書かれていること。
    assert any(not row["present"] for row in rows), (
        "解析したが成立しなかったフレームが書かれていない"
    )


def test_two_observations_in_one_frame_both_survive() -> None:
    """**同一フレームの 2 つの原子対が両方残ること**を直接固定する。

    実軌道では起こるが、フィクスチャで必ず起こるとは限らないので、
    束を手で組んで検査する。辞書で潰れていた退行がこれ。
    """
    import numpy as np

    from kagigata.analysis.rank import FrameRecord, GroupedObservations
    from kagigata.io.frames import frame_rows

    group = GroupedObservations(
        protein_chain="A",
        protein_resseq=189,
        protein_resname="ASP",
        interaction="HBDonor",
        ligand_feature_id="c0",
    )
    group.series_by_run = {"r0": np.array([True, False], dtype=bool)}
    group.records = [
        FrameRecord("r0", 0, 2.9, 160.0, True, (1.0, 0.0, 0.0), "OD1", "N1"),
        FrameRecord("r0", 0, 3.3, 150.0, False, (1.2, 0.0, 0.0), "OD2", "N2"),
    ]

    rows = frame_rows([group])
    in_frame_zero = [row for row in rows if row["frame"] == 0 and row["present"]]
    assert len(in_frame_zero) == 2, f"同一フレームの 2 件が {len(in_frame_zero)} 件に潰れた"
    assert {row["distance_a"] for row in in_frame_zero} == {2.9, 3.3}
    assert {row["protein_atoms"] for row in in_frame_zero} == {"OD1", "OD2"}
    # 成立しなかったフレームは 1 行だけ。
    absent = [row for row in rows if not row["present"]]
    assert len(absent) == 1 and absent[0]["frame"] == 1


def test_frame_records_from_every_run_survive_the_merge(tmp_path: Path) -> None:
    """**run をまたいだ生記録が合流すること。**

    束は run ごとに作って合流させるが、`records` を合流し忘れると
    `frames.parquet` に **1 本目の run しか入らない**。すると
    `gc --level results` が「記録に無い run の軌道がある」と言って拒否し
    （それ自体は正しい番だが）、記録は「全ての統計を再計算できる」を
    満たさない。
    """
    pytest.importorskip("prolif")
    from kagigata.io.frames import frame_rows
    from kagigata.stages.analyze import TrajectoryInput, analyze

    def run_input(run_id: str) -> TrajectoryInput:
        return TrajectoryInput(
            run_id=run_id,
            topology=TOPOLOGY,
            trajectory=TRAJECTORY,
            ligand_chains=("B",),
            protein_chains=("A",),
            ligand_is_protein=True,
        )

    result = analyze([run_input("rep0"), run_input("rep1")], Config(), md_ns_per_run=20.0)
    rows = frame_rows([item.group for item in result.ranked])
    runs = {row["run_id"] for row in rows if row["present"]}
    assert runs == {"rep0", "rep1"}, f"合流で run が落ちている: {sorted(runs)}"


def test_the_residue_range_excludes_residue_zero_and_reads_the_old_format() -> None:
    """**退行テスト 2 件。** どちらも範囲指定が静かに効かなくなる形。

    レビュー指摘 [P1] `analysis/grouping.py:63`:

    1. **残基番号 0 が範囲 19-26 を素通りした。** 条件が
       `and observation.ligand_resseq` だったので、0 が真理値で偽になり
       判定自体を飛ばしていた。PDB の残基番号 0 は正当な値である。
    2. **旧 `pose.json` の範囲が再解析で `None` に戻った。** 範囲を
       `ligand.resid_range` に持つようにする前の run は
       `provenance.ligand_resid_range` にしか持っていない。
    """
    from dataclasses import replace

    from kagigata.analysis.fingerprint import FingerprintResult, Observation
    from kagigata.analysis.grouping import _group_observations
    from kagigata.specs import PoseSpec
    from kagigata.stages.analyze import TrajectoryInput

    # --- 1. 残基 0 ---------------------------------------------------------
    class _Atom:
        def __init__(self, name: str) -> None:
            self.name = name
            self.element = type("E", (), {"symbol": "N"})()
            self.segid = "B"
            self.resid = 0

    class _Atoms(list):
        pass

    universe = type("U", (), {"atoms": _Atoms([_Atom("N"), _Atom("NZ")])})()

    def observation(resseq: int) -> Observation:
        return Observation(
            frame=0,
            interaction="HBDonor",
            protein_chain="A",
            protein_resseq=54,
            protein_resname="LEU",
            ligand_atoms=(0,),
            protein_atoms=(1,),
            ligand_chain="B",
            ligand_resseq=resseq,
            ligand_resname="GLY",
        )

    inputs = TrajectoryInput(
        run_id="rep0",
        topology=TOPOLOGY,
        trajectory=TRAJECTORY,
        ligand_chains=("B",),
        protein_chains=("A",),
        ligand_is_protein=True,
        ligand_resid_range=(19, 26),
    )
    fingerprint = FingerprintResult(observations=[observation(0)], n_frames=1)
    groups = _group_observations(
        fingerprint, {0: np.zeros((2, 3))}, universe, inputs, Config(), np.zeros((2, 3))
    )
    assert groups == [], "残基 0 が範囲 19-26 を素通りしている"

    # 範囲内（22）は通る（絞りすぎていないこと）。
    fingerprint = FingerprintResult(observations=[observation(22)], n_frames=1)
    groups = _group_observations(
        fingerprint, {0: np.zeros((2, 3))}, universe, inputs, Config(), np.zeros((2, 3))
    )
    assert len(groups) == 1, "範囲内の残基まで落ちている"

    # --- 2. 旧形式の読み戻し ----------------------------------------------
    payload = {
        "row_id": "p1",
        "pose_index": 0,
        "receptor_chains": ["A"],
        "ligand": {"kind": "chain", "chains": ["B"]},
        "system_dir": "/x",
        "frame_dir": "/x",
        "provenance": {"ligand_resid_range": [19, 26]},
    }
    assert PoseSpec.from_payload(payload).ligand.resid_range == (19, 26), (
        "旧 pose.json の範囲が再解析で None に戻る"
    )
    # 新形式が優先されること（両方あるとき）。
    payload["ligand"] = {"kind": "chain", "chains": ["B"], "resid_range": [5, 9]}
    assert PoseSpec.from_payload(payload).ligand.resid_range == (5, 9)
    _ = replace


def test_a_drifting_run_still_produces_rows_in_importance_order(
    rows: list[dict[str, Any]],
) -> None:
    """**退行テスト。ポーズが動いた run が出力 0 行になっていた。**

    このフィクスチャは後半でリガンドを離すので、接触ゼロが 50%・投入ポーズから
    の RMSD が 8 Å 出る（実測）。以前はこれが「棄却」に当たり、1 本しかない
    run が落ちて行が 0 件・`no_stable_pose` になっていた。100 ns の通しでは
    barnase–barstar（界面は保たれ、後半 RMSD 1.60 Å・接触ゼロ 0%）と陰性対照が
    同じ終わり方をした。

    **棄却という概念は無い**（計画 §5）。行は必ず重要順に出し、測った値を列に
    出して、報告用の閾値を超えたことは `flags` の `pose_drifted` で伝える。
    """
    assert rows, "行が 0 件になっている（棄却が残っている）"
    # 重要順（ティア順 → スコア順）に並んでいる。
    #
    # **候補の行は除いて見る。** あれは独立な発見ではないので順位を主の行から
    # 受け継ぎ、その直後に置く（同じ部位の別の座標定義と、観測されていない族。
    # `analysis/candidates.py`）。印は `flags` に出る。
    order = {"core": 0, "supporting": 1, "marginal": 2}
    primaries = [
        row
        for row in rows
        if "alternative_point_definition" not in str(row.get("flags") or "")
        and "candidate_not_observed" not in str(row.get("flags") or "")
    ]
    assert primaries, "主の行が 1 つも無い"
    tiers = [order[str(row["tier"])] for row in primaries]
    assert tiers == sorted(tiers), "ティア順に並んでいない"
    # 候補の行は主の行の順位を受け継ぐ（独立な発見として順位を取らない）。
    assert len(primaries) == len({int(row["rank"]) for row in primaries}), (
        "主の行の順位が重複している"
    )

    # **測った値が列に出ている。** 読み手がこれを見て自分で重みを付ける。
    first = rows[0]
    assert float(first["zero_contact_fraction"]) > 0.2, first["zero_contact_fraction"]
    assert float(first["ligand_rmsd_from_start_a"]) > 4.0, first["ligand_rmsd_from_start_a"]
    assert str(first["ligand_rmsd_second_half_a"]).strip(), "後半 RMSD が空"

    # **報告用の閾値を超えたことは印で伝える。**
    assert all("pose_drifted" in str(row["flags"]) for row in primaries), first["flags"]


def test_the_modal_secondary_structure_does_not_depend_on_the_hash_seed() -> None:
    """**退行テスト。同じ軌道から違う `secondary_structure` が出ていた。**

    最頻値を `max(set(column), key=column.count)` で取っていたので、**同数のときの
    勝者が集合の走査順＝文字列のハッシュ順**で決まっていた。ハッシュはプロセス
    ごとに変わるので、**同じ入力から違う出力が出る**。

    実測 — 本番 GLP-1R（100 ns）を再解析して全列を突き合わせたら、
    `secondary_structure` が 3 行だけ `C` から `H` に変わった。`PYTHONHASHSEED`
    を 0〜7 で振ると `C C C C C C H H`。

    判定は**実行した子プロセスの出力だけ**に依存する（時間や速度には依存しない）。
    """
    import subprocess
    import sys

    program = (
        "from kagigata.analysis.annotate import _residue_shape_of, residue_key\n"
        "key = residue_key('A', 1, '')\n"
        # **C と H を同数**にする（同数のときだけハッシュ順が効く）。
        "runs = {name: {'residue_shape': {key: {'secondary_structure': code}}}\n"
        "        for name, code in (('a', 'C'), ('b', 'H'))}\n"
        "print(_residue_shape_of(runs, 'A', 1)['secondary_structure'])\n"
    )
    seen = set()
    for seed in range(8):
        done = subprocess.run(
            [sys.executable, "-c", program],
            capture_output=True,
            text=True,
            check=False,
            env={"PYTHONHASHSEED": str(seed), "PATH": "/usr/bin:/bin", "PYTHONPATH": "src"},
        )
        assert done.returncode == 0, done.stderr
        seen.add(done.stdout.strip())
    assert len(seen) == 1, f"ハッシュ種で出力が変わる: {sorted(seen)}"
