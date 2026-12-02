"""設定モデル。

守っているのは「黙って効かない設定」を作らないこと。綴りを間違えた鍵が無視されると、
設定したつもりの値が効いていないまま 5 日の計算が走る。

既定値そのものを写すテストは書かない（コードが設定を読むときに既に行っている検査を
テストで言い直すな、というハウスルール）。代わりに、**その既定値が選ばれた理由から
来る不変条件**を検査する。
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from kagigata.config.schema import PRESENCE_CUTOFFS, STRICT_CUTOFFS, Config


def test_defaults_construct() -> None:
    Config()


def test_a_misspelt_key_is_refused() -> None:
    """extra='forbid' の意味。黙って無視されると設定したつもりの値が効かない。"""
    with pytest.raises(ValidationError):
        Config(md={"nss": 20})  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        Config(no_such_block={})  # type: ignore[call-arg]


def test_gpu_pool_has_no_default() -> None:
    """明示を強制するという判断。もっともらしい既定は別ジョブに衝突する。"""
    assert Config().resources.gpu_ids is None


def test_jobs_per_gpu_above_one_requires_mps() -> None:
    """MPS 無しでは並行コンテキストがタイムスライスしてスループットが上がらない。

    黙って遅くなるより、要求を明示させて落とす。
    """
    with pytest.raises(ValidationError, match="mps=true"):
        Config(resources={"jobs_per_gpu": 2})  # type: ignore[arg-type]
    Config(resources={"jobs_per_gpu": 2, "mps": True})  # type: ignore[arg-type]


def test_top_n_cannot_exceed_the_poses_vina_keeps() -> None:
    with pytest.raises(ValidationError, match="保持しないポーズ"):
        Config(docking={"top_n": 50, "n_poses": 20})  # type: ignore[arg-type]


def test_frame_verdict_thresholds_are_ordered() -> None:
    with pytest.raises(ValidationError, match="verdict_green_a"):
        Config(frame={"verdict_green_a": 3.0, "verdict_amber_a": 2.0})  # type: ignore[arg-type]


def test_negative_md_length_is_refused() -> None:
    with pytest.raises(ValidationError):
        Config(md={"ns": -5})  # type: ignore[arg-type]


def test_interaction_prior_is_empty_by_default() -> None:
    """**cuFEP の INTERACTION_WEIGHTS を流用しないという判断。**

    あの重みは Boresch 拘束のアンカー残基選択用で、stacking が 0.1、Hydrophobic は
    項目すら無い。ファーマコフォア重要度に流用すると疎水・芳香が系統的に沈み、
    MDM2-p53 の正解（Phe19/Trp23/Leu26 — まさに疎水・芳香）を自分で埋めてしまう。
    """
    assert Config().ranking.interaction_prior == {}


def test_score_weights_sum_to_one() -> None:
    """重みの和が 1 であることで、スコアが 0-1 に収まり解釈できる。"""
    ranking = Config().ranking
    total = (
        ranking.w_occupancy
        + ranking.w_reproducibility
        + ranking.w_persistence
        + ranking.w_geometry
        + ranking.w_precision
    )
    assert total == pytest.approx(1.0)


def test_a_single_replica_still_has_a_reproducibility_axis() -> None:
    """**既定が 1 レプリカになったので、代用の軸が必ず要る。**

    `tier_of` は `core` と `supporting` の両方に `n_runs_observed >= 2` を要求する。
    1 レプリカでそのまま測ると**全ての相互作用が `marginal` になり、主たる出力である
    ティアが無意味になる**。`analysis.reproducibility_blocks` が時間ブロックで
    代用するので、その整合をここで固定する。

    片方だけ変える変更（レプリカを 1 にしてブロックを 1 にする、など）を止めるのが
    この検査の役目。保証が弱まることは `reproducibility_basis` 列で開示している
    （`test_replicate_axis.py` に挙動、`docs/protocol.md` に何が測れないか）。
    """
    config = Config()
    if config.md.replicas < 2:
        assert config.analysis.reproducibility_blocks >= 2, (
            f"replicas={config.md.replicas} なのに "
            f"reproducibility_blocks={config.analysis.reproducibility_blocks}。"
            "この組み合わせでは全ての相互作用が marginal になる"
        )


def test_count_all_combinations_is_on() -> None:
    """ProLIF の既定 count=False は、別のリガンド基が同じ相互作用を満たしている事実を
    静かに落とし、ファーマコフォア帰属を壊す。"""
    assert Config().analysis.count_all_combinations is True


def test_water_bridge_is_refused_rather_than_silently_accepted() -> None:
    """**提供できない機能を受け取ってはいけない。**

    レビュー指摘 [P2] `analysis/fingerprint.py:61`: `water_bridge=true` は ProLIF の
    相互作用名を足すだけで、軌道には水が保存されず（`md.keep_*` はリガンド＋ポケット
    残基のみ）、ProLIF に渡す水の選択も無い。つまり**設定は通るが水媒介は 1 件も
    出ない**。それが分かるのは 100 ns の MD が終わったあと。

    設定を読んだ時点で落とせば、計算を始める前に分かる。
    """
    assert Config().analysis.water_bridge is False
    with pytest.raises(ValidationError, match="water_bridge"):
        Config(analysis={"water_bridge": True})  # type: ignore[arg-type]


def test_hmr_is_solute_only() -> None:
    """水に HMR をかけると再配向が約 1.5 倍遅くなり、水媒介の解析が壊れる。"""
    assert Config().md.hmr_solute_only is True


def test_the_equilibration_default_equals_the_stage_schedule() -> None:
    """**既定が段の合計と一致すること。**

    `md.equilibration_ns` は後から設定にしたもので、既定 1.1 は
    `EQUILIBRATION_STAGES`（0.1 + 0.4 + 0.6）の合計そのもの。つまり
    **設定を足す前と同じ挙動**という約束である。段の表だけを変えて既定を
    置き忘れると、拘束の抜き方は変わったのに合計は変わらない（またはその逆）
    という静かなずれになるので、ここで縛る。
    """
    from kagigata.stages.md import EQUILIBRATION_STAGES

    schedule = sum(length for _force, length in EQUILIBRATION_STAGES)
    assert Config().md.equilibration_ns == pytest.approx(schedule), (
        f"既定 {Config().md.equilibration_ns} が段の合計 {schedule} と違う"
    )


def test_flicker_filter_is_on() -> None:
    """フィルタ無しのイベント計数はカットオフのちらつきを測る（10-100 倍に膨らむ）。"""
    assert Config().analysis.flicker_frames >= 1


def test_save_interval_resolves_lifetimes() -> None:
    """寿命の分解能は保存間隔が床になる。平均寿命を報告するなら細かく取る必要がある。"""
    assert Config().md.save_interval_ps <= 20.0


# --------------------------------------------------------------------------
# ProLIF のカットオフ
# --------------------------------------------------------------------------
def test_both_cutoff_sets_cover_the_same_interactions() -> None:
    """片方にしか無い種があると、その種の occupancy_strict が作れない。"""
    assert set(PRESENCE_CUTOFFS) == set(STRICT_CUTOFFS)


def test_strict_is_actually_stricter() -> None:
    """2セットある意味は、差がカットオフ感度を表すこと。strict が緩いと意味が逆転する。"""
    for name, presence in PRESENCE_CUTOFFS.items():
        strict = STRICT_CUTOFFS[name]
        assert strict["distance"] <= presence["distance"], f"{name} の strict が緩い"


def test_cutoffs_exclude_vdw_contact() -> None:
    """ProLIF の既定セットに入っているが採用しない。"""
    assert "VdWContact" not in PRESENCE_CUTOFFS


def test_every_cutoff_entry_has_a_distance() -> None:
    for name, values in PRESENCE_CUTOFFS.items():
        assert "distance" in values, f"{name} に distance が無い"


# --------------------------------------------------------------------------
# 自己記述
# --------------------------------------------------------------------------
def test_every_field_carries_a_description() -> None:
    """`kagigata schema config` が運ぶ説明。無い項目は使い方が分からない。"""
    schema = Config.model_json_schema()
    missing: list[str] = []
    for name, definition in schema.get("$defs", {}).items():
        for field, spec in definition.get("properties", {}).items():
            if not spec.get("description"):
                missing.append(f"{name}.{field}")
    for field, spec in schema.get("properties", {}).items():
        if "$ref" in spec or "allOf" in spec:
            continue
        if not spec.get("description"):
            missing.append(field)
    assert not missing, f"description の無い設定項目: {missing}"


def test_schema_config_carries_the_prolif_cutoffs() -> None:
    """カットオフはモデルの外にあるので、スキーマで添えないと利用者に届かない。"""
    from kagigata import schemas

    payload = schemas.get("config")
    assert "prolif_cutoffs" in payload
    assert set(payload["prolif_cutoffs"]["presence"]) == set(PRESENCE_CUTOFFS)
    # タプル（角度の範囲）が JSON の配列になっていること
    assert payload["prolif_cutoffs"]["presence"]["HBDonor"]["DHA_angle"] == [130, 180]


# --------------------------------------------------------------------------
# docs/configuration.md との同期
# --------------------------------------------------------------------------
def test_defaults_match_the_documentation() -> None:
    """**既定値ブロックがコードと byte 一致すること。**

    設定の既定値は「この数字はなぜその値か」を説明する文書と対になっていないと
    意味がない。コードだけ変えると文書が嘘になり、文書だけ変えると読者が実在
    しない設定を書く。どちらも静かに起きるので機械に検査させる。

    意図して既定値を変えたときは
    `python scripts/check_config_docs.py --write` で直し、**根拠の表も手で
    更新すること**（値が変わった理由は機械には書けない）。
    """
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [sys.executable, str(root / "scripts" / "check_config_docs.py")],
        capture_output=True,
        text=True,
        cwd=root,
    )
    assert result.returncode == 0, result.stderr or result.stdout


# --------------------------------------------------------------------------
# 廃止した設定キーと、記録された設定の読み直し
# --------------------------------------------------------------------------
def test_a_recorded_config_with_retired_keys_still_loads(tmp_path: Path) -> None:
    """**旧 run の `resolved_config.yaml` を読めること。**

    `analyze --reanalyze` は「解析版が変わったときに保存済み軌道へ新方式を
    適用する」コマンドである。レビュー指摘 — 旧版の既定から出した設定を
    渡すだけで `md.keep_cutoff_a` / `md.keep_all_solute` を未知の鍵として
    **exit 2** を返し、**旧データに新方式を当てられなかった**。

    読み飛ばしたことは進捗イベントで言う（黙って無視しない）。
    """
    from kagigata.config.load import RETIRED_KEYS, load_recorded_config

    recorded = tmp_path / "resolved_config.yaml"
    recorded.write_text(
        "md:\n  keep_cutoff_a: 10.0\n  keep_all_solute: false\n  ns: 100.0\n"
        "resources:\n  gpu_ids: '6,7'\n",
        encoding="utf-8",
    )
    config = load_recorded_config(str(recorded))
    assert config.md.ns == 100.0, "生きている設定が落ちている"
    assert set(RETIRED_KEYS) == {"md.keep_cutoff_a", "md.keep_all_solute"}, RETIRED_KEYS


def test_a_user_written_config_with_a_retired_key_is_still_refused(tmp_path: Path) -> None:
    """**利用者が書いた設定では引き続き拒否する。**

    設定したつもりの値が効かないまま計算が走るのを避けるため。
    読み飛ばすのは「機械が書いた記録」を読むときだけである。
    """
    from kagigata.config.load import load_config
    from kagigata.errors import UsageError

    path = tmp_path / "mine.yaml"
    path.write_text("md:\n  keep_cutoff_a: 10.0\n", encoding="utf-8")
    with pytest.raises(UsageError) as caught:
        load_config(str(path))
    assert "keep_cutoff_a" in str(caught.value)


def test_an_unknown_key_in_a_recorded_config_is_still_refused(tmp_path: Path) -> None:
    """廃止した鍵**以外**の未知の鍵は、記録された設定でも拒否する。

    「何でも読み飛ばす」移行にすると、綴り違いが黙って通る。
    読み飛ばす根拠は `RETIRED_KEYS` に名前が載っていることだけ。
    """
    from kagigata.config.load import load_recorded_config
    from kagigata.errors import UsageError

    path = tmp_path / "typo.yaml"
    path.write_text("md:\n  keep_cutof_a: 10.0\n", encoding="utf-8")
    with pytest.raises(UsageError):
        load_recorded_config(str(path))
