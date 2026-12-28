"""#9, #10, #13. 期待値は合成した系列と入力の幾何から直接決める。"""

import numpy as np
import pytest
from pydantic import ValidationError

from kagigata.analysis.rank import GroupedObservations, rank_groups, score_of, tier_of
from kagigata.analysis.residue_metrics import _pocket_states
from kagigata.config.schema import Config
from kagigata.stats.bootstrap import block_length_for, occupancy_with_ci_by_run


def test_short_series_never_rewards_a_missing_lower_bound():
    c = Config()
    for pct in (51, 99, 100):
        g = GroupedObservations("A", 1, "ALA", "Hydrophobic", "c1")
        g.series_by_run["r0"] = np.arange(100) < pct
        row = rank_groups([g], c, frame_interval_ns=0.02, md_ns_per_run=2)[0]
        assert row.tier == "supporting"
        assert row.metrics["occupancy_per_run"] == {"r0": pct / 100}
        assert row.metrics["occupancy_between_run_sd"] is None
        if pct == 100:
            assert row.metrics["tau_int_ns"] is None
    assert (
        tier_of({"occupancy": 1.0, "occupancy_ci95_lo": 0.5, "frame_verdict": "RED"}, c) == "core"
    )
    assert score_of({"md_ns_per_run": 2}, c)[1]["S_prec"] != 1


def test_single_transition_does_not_buy_ten_independent_samples():
    result = occupancy_with_ci_by_run(
        {"r0": np.arange(10000) < 5000}, frame_interval_ns=0.01, independent_block_ns=10
    )
    assert result["n_eff"] < 4 and result["ci_lo"] is None
    assert block_length_for([0, 1] * 4) <= 4


def test_pocket_states_are_not_a_green_threshold_crossing():
    rng = np.random.default_rng(13)
    single = rng.normal(1, 0.15, 500).tolist()
    double = rng.normal(1.2, 0.1, 400).tolist() + rng.normal(3.5, 0.1, 100).tolist()
    assert _pocket_states(single, Config())["n_states"] == 1
    assert _pocket_states(double, Config())["n_states"] == 2
    assert _pocket_states(double, Config(frame={"pocket_state_min_fraction": 0.3}))["n_states"] == 1


def test_configuration_refuses_inconsistent_physics_and_overcommit():
    assert Config().retention.decimate_after_analysis is False
    assert Config(membrane={"orientation": "transfer"}).membrane.orientation == "transfer"
    for k, v in [
        ("membrane", {"orientation": "memembed"}),
        ("md", {"independent_equilibration": False}),
        ("frame", {"pooled_core": False}),
        ("md", {"hmr_solute_only": False, "timestep_fs": 4}),
        ("docking", {"scoring": "ad4"}),
        ("docking", {"workers": 2, "threads_per_worker": 3, "cpu_budget": 5}),
        ("analysis", {"n_jobs": 0}),
    ]:
        with pytest.raises(ValidationError):
            Config(**{k: v})


def test_config_leaves_are_read_or_reject_the_alternative():
    import ast
    from pathlib import Path

    # 同名の設定（例えば ranking と snapshot の w_geometry）を区別する。
    # config.analysis.stride と a = config.analysis からの a.stride を数える。
    used = set()
    names = set()
    for path in (Path(__file__).resolve().parents[2] / "src" / "kagigata").rglob("*.py"):
        if path.parent.name == "config":
            continue
        tree = ast.parse(path.read_text())
        aliases = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Attribute):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        aliases.setdefault(target.id, set()).add(node.value.attr)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Attribute) or not isinstance(node.ctx, ast.Load):
                continue
            names.add(node.attr)
            if isinstance(node.value, ast.Attribute):
                used.add((node.value.attr, node.attr))
            elif isinstance(node.value, ast.Name):
                used.update((section, node.attr) for section in aliases.get(node.value.id, ()))
    fixed = {"md.independent_equilibration", "frame.pooled_core", "analysis.water_bridge"}
    for key, block in Config().model_dump().items():
        if not isinstance(block, dict):
            assert key in names, key
            continue
        for name, default in block.items():
            full = f"{key}.{name}"
            if full in fixed:
                with pytest.raises(ValidationError):
                    Config(**{key: {name: not default}})
            else:
                assert (key, name) in used, full


def test_stride_and_parallel_detection_preserve_frame_identity():
    from pathlib import Path

    from kagigata.stages.analyze import TrajectoryInput, analyze

    data = Path(__file__).resolve().parents[1] / "data"
    run = TrajectoryInput(
        run_id="r",
        topology=data / "synthetic_complex_topology.pdb",
        trajectory=data / "synthetic_complex.xtc",
        ligand_chains=("B",),
        protein_chains=("A",),
        ligand_is_protein=True,
    )

    def result(jobs):
        return analyze([run], Config(analysis={"n_jobs": jobs, "stride": 4}), md_ns_per_run=0.4)

    serial, parallel = result(1), result(2)
    assert parallel.n_frames == serial.n_frames == 10
    assert parallel.frame_diagnostics["r"]["sampling"]["source_indices"] == list(range(0, 40, 4))
    assert parallel.parameters["n_jobs"] == 2

    def contacts(output):
        return [
            (
                x.group.key,
                x.metrics["occupancy"],
                x.metrics["mean_lifetime_ns"],
                [(r.frame, r.protein_atoms, r.ligand_atoms) for r in x.group.records],
            )
            for x in output.ranked
        ]

    assert contacts(parallel) == contacts(serial)
    assert any(x.metrics["mean_lifetime_ns"] == pytest.approx(0.2) for x in parallel.ranked)


def test_distinct_subsites_have_their_own_geometry_and_order():
    from kagigata.analysis.groups import FrameRecord
    from kagigata.exports import rows_for

    g = GroupedObservations("A", 1, "ASP", "HBDonor", "f1")
    g.series_by_run = {"run": np.ones(10, dtype=bool)}
    for j, x in enumerate([-3.0, 3.0] + [20.0, 20.2] * 4):
        g.points.append(np.array([x, 0, 0]))
        g.point_runs.append("run")
        g.point_directions.append(np.array([1, 0, 0]) if j < 2 else np.array([0, 1, 0]))
        g.records.append(
            FrameRecord(
                "run", j, 3 if j < 2 else 2.8, 150 if j < 2 else 170, True, (x, 0, 0), point_index=j
            )
        )
    ranked = rank_groups([g], Config(), frame_interval_ns=0.01, md_ns_per_run=0.1)
    rows = rows_for(
        ranked, source_mode="ppi", reference_pdb="x.pdb", n_poses=1, n_replicas=1, row_id="r"
    )
    assert [r["subsite_occupancy"] for r in rows] == [0.8, 0.2]
    assert [r["rmsf"] for r in rows] == [0.1, 3.0]
    assert [r["localized"] for r in rows] == [True, False]
    assert [r["direction_x"] for r in rows] == [0.0, 1.0]
    assert [r["mean_distance_a"] for r in rows] == [2.8, 3.0]
    assert [r["mean_angle_deg"] for r in rows] == [170.0, 150.0]


def test_two_sites_from_a_single_pair_are_not_a_midpoint_or_two_contacts():
    from kagigata.analysis.groups import FrameRecord
    from kagigata.analysis.snapshot_score import group_metrics

    g = GroupedObservations("A", 1, "LYS", "HBAcceptor", "f1")
    g.series_by_run = {"snap": np.ones(1, dtype=bool)}
    for i, x in enumerate([-1.15, 1.15]):
        g.points.append(np.array([x, 0, 0]))
        g.records.append(
            FrameRecord("snap", 0, 3, 150, True, (x, 0, 0), point_index=i, observation_id=0)
        )
    item = rank_groups([g], Config(), frame_interval_ns=0.01, md_ns_per_run=0)[0]
    assert [s.centre[0] for s in item.cluster.subsites] == [-1.15, 1.15]
    assert group_metrics(g)["n_pair_observations"] == 1


def test_geometry_is_weighted_by_run_and_both_angle_windows_matter():
    from kagigata.analysis.snapshot_score import geometry_margin
    from kagigata.pharm.mapping import DirectionKind, mapping_for
    from kagigata.pharm.points import mean_direction
    from kagigata.stats.cluster import split_point_cloud

    cloud = np.zeros((101, 3))
    cloud[-1, 0] = 1.0
    site = split_point_cloud(cloud, runs=["long"] * 100 + ["short"]).subsites[0]
    assert site.centre[0] == pytest.approx(0.5)
    assert mapping_for("XBDonor").direction == DirectionKind.POLAR
    assert geometry_margin(
        "XBDonor", 3.0, 140, (("AXD_angle", 140.0), ("XAR_angle", 90.0))
    ) == pytest.approx(0.5)
    assert geometry_margin(
        "FaceToFace", 4.0, 10, (("plane_angle", 10.0), ("normal_to_centroid_angle", 29.0))
    ) == pytest.approx(0.5)
    assert mean_direction(np.eye(3), DirectionKind.AXIAL) == (None, None)
    axis, _ = mean_direction(-np.array([[1.0, 0, 0]]), DirectionKind.AXIAL)
    assert axis[0] < 0


def test_symmetry_cannot_break_a_ring_or_claim_a_bad_reference():
    from rdkit import Chem

    from kagigata.analysis.pose_qc import graph_permutations, ligand_rmsd_from_start, measure_run

    perms = graph_permutations(Chem.MolFromSmiles("Cc1ccccc1"), 7)
    assert len(perms) == 2
    xyz = np.arange(21).reshape(7, 3) / 10
    partial = xyz.copy()
    partial[[2, 6]] = partial[[6, 2]]
    assert ligand_rmsd_from_start(np.stack([xyz, partial]), permutations=perms) > 0
    assert ligand_rmsd_from_start(np.stack([xyz, xyz[perms[1]]]), permutations=perms) == 0
    m = measure_run(
        "r",
        ligand_positions=np.stack([xyz, partial]),
        submitted_positions=np.full_like(xyz, np.nan),
        zero_contact_fraction=0,
        config=Config(),
    )
    assert m.measured["rmsd_reference"] == "first_saved_frame"


def test_equal_run_statistics_and_interval_retain_disagreement():
    from kagigata.analysis.groups import FrameRecord
    from kagigata.analysis.rank import geometric_quality, position_spread, reproducibility
    from kagigata.analysis.sites import pair_statistics

    group = GroupedObservations("A", 42, "ASP", "HBDonor", "f")
    group.series_by_run = {"a": np.ones(9), "b": np.ones(1)}
    group.strict_frames = {("a", i) for i in range(9)}
    assert geometric_quality(group, 10) == pytest.approx(0.5)
    records = [FrameRecord("a", i, 2.0, 150.0, True, None) for i in range(9)]
    records.append(FrameRecord("b", 0, 3.0, 170.0, False, None))
    stats = pair_statistics(records)
    assert stats["mean_distance_a"] == pytest.approx(2.5)
    assert stats["mean_angle_deg"] == pytest.approx(160)
    xyz = np.array([[0.0, 0, 0], [1.0, 0, 0]])
    assert position_spread({"a": [xyz[0]], "b": [xyz[1]]}, xyz)[
        "sigma_between_run"
    ] == pytest.approx(2**-0.5, abs=1e-4)
    disagree = {"a": np.ones(1000), "b": np.zeros(1000)}
    assert reproducibility(disagree)["occupancy_between_run_sd"] == pytest.approx(2**-0.5)

    def interval(series):
        return occupancy_with_ci_by_run(series, frame_interval_ns=0.1, independent_block_ns=10)

    assert interval(disagree)["ci_lo"] is None
    five = {str(i): np.full(1000, i % 2) for i in range(5)}
    assert interval(five)["ci_lo"] is not None
    rng = np.random.default_rng(1)
    result = interval({"a": rng.random(1000) < 0.9, "b": rng.random(1000) < 0.15})
    assert result["ci_lo"] <= 0.2 and result["ci_hi"] >= 0.85


def test_minor_peak_never_makes_a_false_localized_midpoint():
    from kagigata.stats.cluster import split_point_cloud

    rng = np.random.default_rng(0)
    for count in (100, 500):
        cloud = rng.normal(scale=0.7 / np.sqrt(3), size=(count, 3))
        cloud[4 * count // 5 :, 0] += 2.5
        cluster = split_point_cloud(cloud)
        assert cluster.n_subsites == 2 or not cluster.localized
        if cluster.n_subsites == 2:
            assert cluster.subsites[0].centre[0] == pytest.approx(0.0, abs=0.2)
            assert cluster.subsites[1].centre[0] == pytest.approx(2.5, abs=0.2)
