"""`run --mode snapshot` の本体。**GPU を要求せず、MD のフラグを拒否する。**

`cli.py` から分けてあるのは行数の上限（1 モジュール 600 行）のためだが、切れ目は
自然である: こちらは**資源を 1 つも使わない run** で、あちらは GPU プールの
解決と供給者の起動が仕事の大半を占める。

## MD のフラグは無視せず拒否する

家の規則は「満たせない指定は黙って解決せず拒否」。`--gpu-ids` を渡した人は
GPU が使われると思っているし、`--ns 100` を渡した人は 100 ns の MD が走ると
思っている。黙って無視すると、**利用者は払ったつもりの計算を得られないまま
成果物を受け取る**。

判定は **`ctx.params` の生の値**で行う。`_run_overrides` が `--ns` などを先に
`config` に畳み込むので、解決済みの設定を見ると「既定と同じ値だから指定されて
いない」と読めてしまう。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Final

from . import jsonio
from .cli_support import Settings
from .config.schema import Config
from .errors import ErrorCode, ExitCode, KagigataError, UsageError
from .inputs.ligand_file import read_posed_ligand
from .inputs.report import ValidationReport
from .inputs.rows import SnapshotRow
from .prep.snapshot_reuse import PREP_STAGE

#: 受け付けないフラグ → （理由, ヒント）。
#:
#: `--max-runtime` も入れてある。投入するものが無いので、上限に達する前に
#: 終わるか、達しても止めるものが無い（**効かないフラグを受けない**）。
REFUSED_FLAGS: Final[dict[str, tuple[str, str]]] = {
    "keep": (
        "--mode snapshot には削除する MD の軌道が無いので --keep は効かない",
        "--keep を外すこと",
    ),
    "gpu_ids": (
        "--mode snapshot は GPU を使わないので --gpu-ids は受け付けない",
        "--gpu-ids を外すこと。MD を流すなら --mode ppi か --mode small-molecule を使うこと",
    ),
    "ns": (
        "--mode snapshot は MD を流さないので --ns は効かない",
        "--ns を外すこと。投入した構造 1 つが解析の対象である",
    ),
    "replicas": (
        "--mode snapshot は MD を流さないのでレプリカが無い",
        "--replicas を外すこと。独立な軌道が要るなら --mode ppi か"
        " --mode small-molecule を使うこと",
    ),
    "top_n": (
        "--mode snapshot はポーズを探索しないので --n-poses は効かない",
        "--n-poses を外すこと。投入した構造がそのまま唯一のポーズになる",
    ),
    "jobs_per_gpu": (
        "--mode snapshot は GPU ジョブを作らないので --jobs-per-gpu は効かない",
        "--jobs-per-gpu を外すこと",
    ),
    "mps": (
        "--mode snapshot は GPU を使わないので --mps は効かない",
        "--mps / --no-mps を外すこと",
    ),
    "allow_busy_gpus": (
        "--mode snapshot は GPU を使わないので --allow-busy-gpus は効かない",
        "--allow-busy-gpus を外すこと",
    ),
    "max_runtime": (
        "--mode snapshot には投入して待つものが無いので --max-runtime は効かない",
        "--max-runtime を外すこと",
    ),
}


def refuse_md_flags(params: dict[str, Any]) -> None:
    """MD 専用のフラグが来ていたら拒否する。**生の `ctx.params` を見る。**

    三値の mps は False も明示指定である。
    """
    for key, (reason, hint) in REFUSED_FLAGS.items():
        value = params.get(key)
        if value is None or (key == "allow_busy_gpus" and value is False):
            continue
        raise UsageError(ErrorCode.CONFLICTING_ARGUMENTS, reason, hint)


def refuse_md_stages(force_rerun: str | None) -> None:
    """`--force-rerun md` のような、存在しないステージの指定を拒否する。"""
    if not force_rerun:
        return
    wanted = [name.strip() for name in force_rerun.split(",") if name.strip()]
    from .runner.dag import stages_for

    known = {stage.name for stage in stages_for("snapshot")}
    unknown = [name for name in wanted if name not in known]
    if unknown:
        raise UsageError(
            ErrorCode.INVALID_ARGUMENT,
            f"--mode snapshot に {', '.join(unknown)} というステージは無い"
            f"（あるステージ: {', '.join(sorted(known))}）",
            "構造を作り直すなら `--no-resume` を使うこと",
        )


# **ステージ名は `prep/snapshot_reuse` が持つ**（上の import）。再開の門が
# ヒントに出すので下の層に置いてあり、ここから再公開している
# （1 つのものに 2 つの名前を置かない）。


def _forcing_prep(force_rerun: str | None) -> bool:
    """`--force-rerun prep_snapshot` が来ているか。

    レビュー指摘 [P2]: `refuse_md_stages` が既知のステージとして受け取るのに、
    **その先で何にも使っていなかった** — 構造は再利用され、`prep_snapshot_reuse`
    が stderr に出た。作り直せと言った人は作り直されると思っている。
    """
    if not force_rerun:
        return False
    return PREP_STAGE in {name.strip() for name in force_rerun.split(",")}


def check_stored_conditions(rows: list[SnapshotRow], config: Config, directory: Any) -> None:
    """保存済みの構造が、いまの入力と設定で作られたものか確かめる。**何も書かない。**

    頭部（`stages/snapshot`）が持つ門と**同じ関数**を呼ぶ
    （`check_snapshot_reusable`）。別に書くと、通る条件と通らない条件が 2 か所で
    食い違い、**拒否なのに設定だけが書き換わる**。

    レビュー指摘 2 巡目 [P1]: ここが整形条件だけを見ていたので、`prep.ph` の
    不一致は正しく止まるのに、**SDF の座標を 0.15 Å 動かして許容半径を
    1.5 → 4.0 にすると** SDF の `manifest_mismatch` を返した時点で
    `resolved_config.yaml` は 4.0 になっていた。成功済みの行の来歴は 1.5 の
    ままなので、以降の `report --pymol` がその行を 4.0 で描く。

    照合の対象は頭部と同じ（入力 PDB・整形条件・調製シード・形・SDF）。
    """
    from .prep.snapshot_reuse import REPLICA_INDEX, check_snapshot_reusable
    from .prep.store import SYSTEM_DIRNAME
    from .stages.snapshot import pose_dir_of

    for row in rows:
        pose_dir = pose_dir_of(directory.row_dir(row.row_id))
        system_dir = pose_dir / SYSTEM_DIRNAME
        rep_dir = pose_dir / f"rep_{REPLICA_INDEX}"
        if not (system_dir / "system.json").is_file():
            continue  # まだ作っていない行。頭部が作る。
        # **SDF はここで読む。** 照合に sha256 と canonical SMILES が要る
        # （検証も頭部も同じ関数で読むので、3 度読んでも同じ結論になる）。
        posed = None
        if row.ligand_sdf is not None:
            try:
                posed = read_posed_ligand(row.ligand_sdf)
            except KagigataError:
                continue  # 読めない SDF は頭部が名指しで落とす（ここでは判定しない）
        check_snapshot_reusable(row, posed, config, system_dir, rep_dir)


def snapshot_run(
    settings: Settings,
    config: Config,
    report: ValidationReport,
    params: dict[str, Any],
    *,
    output: str | Path,
    input_path: str | Path,
    row_filter: str | None,
    resume: bool,
    dry_run: bool,
) -> None:
    """検証を通った行をスナップショットとして走らせ、JSON を 1 個出して終わる。"""
    from .files import atomic_write_json
    from .runner.control import write_manifest
    from .runner.plan import build_plan
    from .runner.resources import check_run_disk
    from .runner.rundir import RunDir
    from .runner.snapshot_run import run_snapshot_pipeline

    refuse_md_flags(params)
    refuse_md_stages(params.get("force_rerun"))

    rows = [row for row in report.rows if isinstance(row, SnapshotRow)]
    if row_filter:
        wanted = [name.strip() for name in row_filter.split(",") if name.strip()]
        known = {row.row_id for row in rows}
        unknown = [name for name in wanted if name not in known]
        if unknown:
            raise UsageError(
                ErrorCode.INVALID_ARGUMENT,
                f"--rows に知らない ID がある: {', '.join(unknown)}",
                f"入力にある ID: {', '.join(sorted(known))}",
            )
        rows = [row for row in rows if row.row_id in wanted]

    plan = build_plan(rows, config, "snapshot", [])
    directory = RunDir.create(output)
    with directory:
        directory.check_compatible("snapshot", Path(input_path))
        if dry_run:
            # **plan.json とロック以外は書かない**（MD 経路と同じ規約）。着手前の
            # 見積りが run の状態を作ってしまってはいけない。
            atomic_write_json(directory.plan_path, plan.to_payload())
            jsonio.emit(
                jsonio.ok(
                    {
                        "dry_run": True,
                        "plan_path": str(directory.plan_path),
                        **plan.to_payload(),
                    }
                ),
                fmt=settings.fmt,
            )
            return

        # **保存した構造を書く前に検める。** 拒否は何も書かずに終わる（家の方針）。
        #
        # レビュー指摘 [P1]: 設定を書いてから頭部が条件の違いに気付いていたので、
        # `prep.ph` を 7.4 から 5.0 に変えて再開すると `manifest_mismatch` で
        # 落ちるのに、**`resolved_config.yaml` と manifest は 5.0 に書き換わって
        # いた**。そのあと `analyze --reanalyze` は記録された 5.0 を読んで成功し、
        # pH 7.4 で作られた構造の成果物に「pH 5.0」と書いた。
        # 失敗した run が、嘘を言うディレクトリを残していた。
        reuse = resume and not _forcing_prep(params.get("force_rerun"))
        if reuse:
            check_stored_conditions(rows, config, directory)
        check_run_disk(directory, config, plan, force=not reuse)

        directory.prepare()
        directory.write_resolved_config(config)
        atomic_write_json(directory.plan_path, plan.to_payload())
        write_manifest(
            directory,
            "snapshot",
            Path(input_path),
            config,
            plan,
            snapshot_ids=[row.row_id for row in rows],
        )

        payload, code = run_snapshot_pipeline(rows, config, directory, reuse=reuse)
    jsonio.emit(jsonio.ok(payload), fmt=settings.fmt)
    if code != ExitCode.OK:
        raise SystemExit(code)


__all__ = [
    "PREP_STAGE",
    "REFUSED_FLAGS",
    "check_stored_conditions",
    "refuse_md_flags",
    "refuse_md_stages",
    "snapshot_run",
]
