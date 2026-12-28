"""保存済みのスナップショット構造を**使い回してよいか**の門。

**判定だけを持つ。何も書かない。** 置き場が `prep` なのは、2 つの呼び手が
別の層に居るからである:

- `stages/snapshot`（頭部）— 重い処理の前に通す
- `cli_snapshot` — **設定とマニフェストを書く前**に通す

同じ判定を 2 か所に書くと、通る条件と通らない条件が食い違い、**拒否なのに設定
だけが書き換わる**（レビュー指摘 2 巡目 [P1] で実際に起きた: `prep.ph` は
止まるのに、SDF の座標を動かすと `resolved_config.yaml` だけ新しくなっていた）。
`stages/*` は互いを import できないので、共有できるのは `stages` より下の層に
置いたときだけである。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .. import jsonio
from ..config.schema import Config
from ..errors import ErrorCode
from ..files import read_json
from ..inputs.ligand_file import PosedLigand
from ..inputs.rows import SnapshotRow, normalized_cofactors
from ..io.versions import ANALYSIS_VERSION, PREP_CONDITIONING_VERSION
from ..seeds import seed_for
from .reference import ReferenceChanged
from .store import META_JSON

#: 構造を作り直すステージの名前。**`--force-rerun` に渡せる綴り。**
#:
#: ヒントに出すので、`runner/dag.stages_for("snapshot")` が返す名前と同じで
#: なければならない（実行できないコマンドを案内するのは、案内が無いより悪い）。
PREP_STAGE = "prep_snapshot"

#: スナップショットのポーズとレプリカの番号。**常に 1 つずつ。**
POSE_INDEX = 0
REPLICA_INDEX = 0

#: 解析が読むトポロジの名前。`subset` が何もしていなくてもこの名前にする
#: （「解析が読むトポロジ」の唯一の名前）。
FRAME_PDB = "subset_topology.pdb"


def snapshot_selection(row: SnapshotRow) -> dict[str, Any]:
    """埋没度と調製に渡した選択。SDF の合成後に付く鎖名は含めない。"""
    return {
        "ligand_chains": list(row.ligand_chains),
        "receptor_chains": list(row.receptor_chains),
        "ligand_resid_range": list(row.ligand_resid_range) if row.ligand_resid_range else None,
        "cofactor_resnames": list(row.cofactor_resnames),
    }


def compatible_snapshot_versions(row: SnapshotRow, stored: dict[str, Any]) -> tuple[bool, bool]:
    """整形と埋没度の互換性。旧版の例外は補因子を含まない 3/47 の組に限る。"""
    conditioning = str(stored.get("conditioning_version") or "")
    burial = str(stored.get("burial_analysis_version") or "")
    if (
        (PREP_CONDITIONING_VERSION, ANALYSIS_VERSION) == ("4", "48")
        and (conditioning, burial) == ("3", "47")
        and not row.cofactor_resnames
        and stored.get("selection") == snapshot_selection(row)
    ):
        return True, True
    return conditioning == PREP_CONDITIONING_VERSION, burial == ANALYSIS_VERSION


def check_snapshot_selection(
    row: SnapshotRow, posed: PosedLigand | None, stored: dict[str, Any]
) -> None:
    """構造の選択と SDF は再開・再解析で同じものを要求する。"""
    expected = snapshot_selection(row)
    selection = stored.get("selection")
    if isinstance(selection, dict):
        names = selection.get("cofactor_resnames")
        if isinstance(names, list) and all(isinstance(name, str) for name in names):
            selection = dict(selection, cofactor_resnames=list(normalized_cofactors(names)))
    comparisons = [
        ("selection", selection, expected),
        ("shape", stored.get("shape"), "chains" if posed is None else "posed_ligand"),
    ]
    for key in ("receptor_chains", "ligand_chains"):
        if expected[key]:
            comparisons.append((key, stored.get(key), expected[key]))
    if posed is not None:
        ligand = stored.get("ligand") or {}
        for key in ("sha256", "canonical_smiles"):
            comparisons.append((key, ligand.get(key), posed.record.get(key)))
    for key, was, now in comparisons:
        if was is not None and was == now:
            continue
        raise ReferenceChanged(
            ErrorCode.MANIFEST_MISMATCH,
            f"{row.row_id}: 保存構造の {key} と現在の入力が一致しない",
            "元の入力を復元するか、別の出力先で実行すること。入力 CSV が同じなら "
            "run --mode snapshot --force-rerun prep_snapshot で作り直すこともできる",
            locus={"row": row.row_id},
            details={"field": key, "stored": was, "requested": now},
        )


def check_snapshot_reusable_seed(meta: dict[str, Any], config: Config, *, row_id: str) -> None:
    """保存した構造の調製シードが、いまの設定から出る値と同じか。

    **シードは水素の初期配置を決めるので、違えば別の構造である。** 照合して
    いなかったので、既定シードで完了した出力先に `--seed 91234` を指定すると
    保存構造をそのまま再利用していた（レビュー指摘 2 巡目 [P1]。実測で、同じ
    シードを新しい出力先に流すと検出が 1 行増え、検索クエリまで変わる）。

    `analyze --reanalyze` からも呼ぶ。あちらは構造を作り直さないので、設定と
    保存構造が食い違ったまま採点すると**来歴が構造と合わなくなる**
    （レビュー指摘 3 巡目 [P1]: 別の行のシードが来歴に載った）。
    """
    stored = dict((meta or {}).get("snapshot") or {})
    was_seed = stored.get("hydrogen_seed")
    now_seed = seed_for(config.seed, row_id, POSE_INDEX, REPLICA_INDEX, stage="prep_snapshot")
    if was_seed is not None and int(was_seed) == int(now_seed):
        return
    raise ReferenceChanged(
        ErrorCode.MANIFEST_MISMATCH,
        f"{row_id}: 保存した構造は調製シード {was_seed} で作られているが、"
        f"いまの設定から出るのは {now_seed} である（水素の位置が変わる）",
        "`--seed` を元に戻すか、別の出力先を指定するか、`--no-resume` で作り直すこと",
        locus={"row": row_id},
        details={"field": "hydrogen_seed", "stored": was_seed, "requested": int(now_seed)},
    )


def check_snapshot_reusable(
    row: SnapshotRow,
    posed: PosedLigand | None,
    config: Config,
    system_dir: Path,
    rep_dir: Path,
) -> dict[str, Any] | None:
    """保存済みの構造が使えるか。**使えるなら読んだ記録を、無いなら `None`。**

    **条件が違うなら拒否する**（黙って作り直さない）。照合するのは

    1. 入力 PDB の内容（sha256）
    2. 整形条件（`prep.ph` など）
    3. **調製のシード** — 水素の位置を決めるので、違えば別の構造である
    4. 形（鎖か配置済み配位子か）
    5. 低分子の形では **SDF の sha256 と canonical SMILES**（あのファイルが化学と
       ポーズの両方を決めるので、差し替わったら別の計算である）

    **`cli_snapshot` が設定を書く前にも同じ関数を呼ぶ。** 別に書くと、通る条件と
    通らない条件が 2 か所で食い違い、**拒否なのに設定だけが書き換わる**
    （レビュー指摘 2 巡目 [P1]: `prep.ph` は直っていたが、SDF の座標を 0.15 Å
    動かして許容半径を 1.5 → 4.0 にすると、SDF の `manifest_mismatch` を返した
    時点で `resolved_config.yaml` は 4.0 になっていた）。

    何も書かない。読むだけである。
    """
    from ..frame.inputframe import FRAME_JSON, InputFrame
    from ..prep.reference import (
        check_reference_unchanged,
        check_snapshot_conditions_unchanged,
    )

    needed = (system_dir / META_JSON, system_dir / FRAME_JSON, rep_dir / FRAME_PDB)
    if not all(path.exists() for path in needed):
        return None
    try:
        meta = read_json(system_dir / META_JSON)
    except (OSError, ValueError):
        return None
    stored = dict(meta.get("snapshot") or {})
    if not stored.get("ligand_chains") and not stored.get("receptor_chains"):
        # この仕組みより前の記録（鎖を残していない）。確認できないので使い回さない。
        return None
    frame = InputFrame.load(system_dir)
    check_reference_unchanged(
        frame,
        row.pdb_path,
        row_id=row.row_id,
        what="保存した構造",
        # **このモードにあるステージ名を出す。** `prep` は無いので、言われた
        # とおりに打つと `invalid_argument` になる（レビュー指摘 11 巡目 [P3]）。
        rebuild_stage=PREP_STAGE,
    )
    check_snapshot_conditions_unchanged(meta, config, row_id=row.row_id)

    # **調製のシードも照合する**（レビュー指摘 2 巡目 [P1]）。
    #
    # シードは水素の初期配置を決めるので、違えば別の構造である。照合していな
    # かったので、既定シードで完了した出力先に `--seed 91234` を指定すると
    # **保存構造をそのまま再利用**していた。実測で、同じ 91234 を新しい出力先に
    # 流すと検出が 31 → 32 行になり、B:GLY23 の H 結合アクセプターが加わって
    # 検索クエリまで変わる（使われた調製シードは再開 416897684 / 新規 665185151）。
    check_snapshot_reusable_seed(meta, config, row_id=row.row_id)

    if "selection" not in stored:
        return None  # 旧版には範囲と補因子が無い。通常再開では再調製できる。
    check_snapshot_selection(row, posed, stored)

    structure_ok, burial_ok = compatible_snapshot_versions(row, stored)
    if not structure_ok:
        # **整形の版が違う構造は使い回さない。** 作り直しは数秒である。
        #
        # 真偽値（`planar_nh_aligned`）で見ていたときは**世代を区別できなかった**
        # （レビュー指摘 8 巡目 [P2]: 入力の水素も動かしていた世代もあれを `true` に
        # するので、新しい版が「現行の構造」として使い回し、通常再開も再解析も
        # 旧い水素座標のまま成功した。3INS の B:Leu6 が 139.65° のはずが 160.41°、
        # 順位 7 のはずが 3 で検索点に入った）。
        jsonio.progress(
            "prep_snapshot_rebuild_old_conditioning",
            row=row.row_id,
            stored=stored.get("conditioning_version"),
            current=PREP_CONDITIONING_VERSION,
            note="別の整形の版で作った構造なので、作り直す",
        )
        return None
    if not burial_ok:
        # **埋没度を測った版が違う。** 保存した面積は現在の定義のものではないので
        # 使い回さない（レビュー指摘 2 巡目 [P1]）。構造の作り直しは数秒である。
        jsonio.progress(
            "prep_snapshot_rebuild_stale_burial",
            row=row.row_id,
            stored=stored.get("burial_analysis_version"),
            current=ANALYSIS_VERSION,
            note="保存した埋没度は別の解析版で測ったものなので、構造を作り直す",
        )
        return None

    return meta


__all__ = [
    "FRAME_PDB",
    "POSE_INDEX",
    "PREP_STAGE",
    "REPLICA_INDEX",
    "check_snapshot_reusable",
    "check_snapshot_reusable_seed",
    "check_snapshot_selection",
    "compatible_snapshot_versions",
    "snapshot_selection",
]
