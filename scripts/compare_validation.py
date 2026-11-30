#!/usr/bin/env python3
"""検証系の出力を**先に書いた期待値**と照合する。

    python scripts/compare_validation.py runs/val100_trypsin runs/val100_mdm2 ...
    python scripts/compare_validation.py --list
    python scripts/compare_validation.py --auto      # runs/val100_* を全部

**なぜスクリプトなのか。** 突き合わせを目分量でやると、結果を見てから基準が
動く。「Leu26 は 0.19 だったが惜しいので当たりとする」のような読み方は、
検証を検証でなくする。期待値をコードに置いて、**結果を見る前に固定する**。

**期待値は `docs/validation.md` と計画 §14 から取っている。** ここで新しく
決めてはいない。判定は 3 つだけ:

    必須（must）      core に入っていなければ失敗
    禁止（must_not）  core に入っていたら失敗
    注目（watch）     失敗にはしないが必ず表示する（判断が要る項目）

## 新旧を比べるときの注意

既定が変わったので、**同じ指標の比較にならない**（`docs/validation.md`）:

- `reproducibility` の意味が変わった（1 レプリカなので時間ブロックで代用）
- `sigma_between_run` は空になる
- `ANALYSIS_VERSION` / `RANKING_VERSION` が 1 → 2

したがって「core の件数の増減」は判定に使わない。**既知の正解が core に
入っているか**だけを見る。
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Criterion:
    """1 つの照合条件。`core` に入っている行に対して当てる。

    どの列をどう見るかを明示する。残基番号は**タンパク質側とリガンド側で
    別の列**なので、`side` で指定する（PPI では期待値がリガンド側に来る）。
    """

    label: str
    #: "protein" か "ligand"。
    side: str = "protein"
    resseq: int | None = None
    resname: str | None = None
    #: `interaction_type` のいずれか。空なら種を問わない。
    interactions: tuple[str, ...] = ()
    #: `pharmacophore_type` のいずれか。空なら問わない。
    pharmacophores: tuple[str, ...] = ()

    def matches(self, row: dict[str, str]) -> bool:
        prefix = "protein" if self.side == "protein" else "ligand"
        if self.resseq is not None and str(row.get(f"{prefix}_resseq", "")) != str(self.resseq):
            return False
        if (
            self.resname is not None
            and str(row.get(f"{prefix}_resname", "")).upper() != self.resname.upper()
        ):
            return False
        if self.interactions and row.get("interaction_type", "") not in self.interactions:
            return False
        return not (
            self.pharmacophores and row.get("pharmacophore_type", "") not in self.pharmacophores
        )


@dataclass(frozen=True)
class Expectation:
    """1 つの検証系に対する期待値。"""

    run_name: str
    description: str
    must: tuple[Criterion, ...] = ()
    must_not: tuple[Criterion, ...] = ()
    watch: tuple[Criterion, ...] = ()
    #: `frame_verdict` がこの集合に入っていること。空なら問わない。
    frame_verdicts: tuple[str, ...] = ()
    #: core が 0 件であること（陰性対照）。
    expect_no_core: bool = False
    notes: tuple[str, ...] = field(default_factory=tuple)


#: **結果を見る前に固定した期待値。** 出所は `docs/validation.md` と計画 §14。
EXPECTATIONS: dict[str, Expectation] = {
    "trypsin": Expectation(
        run_name="trypsin",
        description="トリプシン + ベンザミジン。S1 の Asp189 塩橋が陽性対照",
        must=(
            Criterion(
                label="Asp189 の塩橋（リガンド側が PosIonizable）",
                resseq=189,
                resname="ASP",
                interactions=("Cationic",),
            ),
        ),
        watch=(
            Criterion(
                label="Ser190 / Gly219 など S1 の H 結合", interactions=("HBDonor", "HBAcceptor")
            ),
        ),
        notes=("2 ns × 3 レプリカでは占有率 0.998 / CI 下限 0.995 だった",),
    ),
    "mdm2": Expectation(
        run_name="mdm2",
        description="MDM2 - p53 ペプチド。Phe19 / Trp23 / Leu26 が溝に入る",
        must=(
            Criterion(label="p53 Trp23（疎水・芳香）", side="ligand", resseq=23, resname="TRP"),
            Criterion(label="p53 Phe19（疎水・芳香）", side="ligand", resseq=19, resname="PHE"),
        ),
        watch=(
            # **2 ns では外した（0.19）。100 ns で入るかが見どころ。**
            Criterion(
                label="p53 Leu26（2 ns では core に届かなかった）",
                side="ligand",
                resseq=26,
                resname="LEU",
            ),
            Criterion(
                label="Trp23 NH → Leu54 主鎖の Donor",
                resseq=54,
                resname="LEU",
                interactions=("HBDonor",),
            ),
        ),
        notes=(
            "2 ns では Trp23 が rank 1、Phe19 が rank 2、Leu26 は占有率 0.19 で外れた",
            "計画 §4.3 で相互作用種の事前重みを既定で入れないのは、この系の正解"
            "（疎水・芳香）を自分で沈めないため",
        ),
    ),
    "barnase": Expectation(
        run_name="barnase",
        description="barnase - barstar。剛直な界面なので frame 機構の陽性対照",
        must=(
            Criterion(
                label="Asp35 または Asp39 との接触",
                interactions=("Cationic", "HBDonor", "HBAcceptor"),
            ),
        ),
        watch=(Criterion(label="Lys27 / Arg59 / Arg83（既知のホットスポット）", side="ligand"),),
        frame_verdicts=("GREEN",),
        notes=(
            "**frame_verdict が GREEN で出なければ frame 機構自体が壊れている**（計画 §14）",
            "2 ns のときの fit RMSD は 0.62 / 0.97 / 1.036 Å で閾値 1.0 Å に重なっていた。"
            "100 ns 1 本でどう出るかが閾値の判断材料",
        ),
    ),
    "negative": Expectation(
        run_name="negative",
        description="結晶パッキング風の 2 鎖（陰性対照）",
        expect_no_core=True,
        notes=("2 ns × 3 レプリカでは core 0 件、最大占有率 0.163 だった",),
    ),
    "cdk2": Expectation(
        run_name="cdk2",
        description="CDK2 + スタウロスポリン。ATP 競合阻害剤",
        must=(
            Criterion(
                label="ヒンジ Leu83 主鎖との H 結合",
                resseq=83,
                resname="LEU",
                interactions=("HBDonor", "HBAcceptor"),
            ),
        ),
        watch=(
            # **今日直した形式電荷の処理が効いているかが見える項目。**
            Criterion(
                label="Asp86 とのイオン性接触（protonated アミン）",
                resseq=86,
                resname="ASP",
                interactions=("Cationic",),
            ),
            Criterion(label="背面ポケットの疎水接触", interactions=("Hydrophobic",)),
        ),
    ),
    "decoy": Expectation(
        run_name="decoy",
        description="トリプシン S1 + ベンズアミド（陰性対照。電荷だけを外した）",
        must_not=(
            Criterion(
                label="Asp189 の塩橋（**出てはいけない**）",
                resseq=189,
                resname="ASP",
                interactions=("Cationic",),
            ),
        ),
        watch=(
            Criterion(
                label="疎水・芳香の接触（骨格は同じなので出てよい）",
                interactions=("Hydrophobic", "PiStacking"),
            ),
        ),
        notes=(
            "受容体と箱は examples/trypsin と完全に同一（md5 一致）。変数はリガンドの電荷だけ",
            "塩橋が core に出たら、形式電荷の処理か ProLIF のイオン性判定が"
            "形だけで成立している疑いになる",
        ),
    ),
    "hivpr": Expectation(
        run_name="hivpr",
        description="HIV-1 プロテアーゼ二量体 + ダルナビル",
        must=(Criterion(label="Asp25 または Asp25' との H 結合", resseq=25, resname="ASP"),),
        watch=(
            Criterion(label="Val82 の疎水接触", resseq=82, resname="VAL"),
            Criterion(label="Ile84 の疎水接触", resseq=84, resname="ILE"),
        ),
        notes=(
            "**触媒 Asp25/Asp25' は片方がプロトン化しているのが通説だが、PDBFixer は"
            "pH 7.4 で両方を脱プロトン化する。** ambiguous_protonation_nearby が"
            "立っているかを必ず見ること（仮定が結果を支配する例）",
        ),
    ),
    "bclxl": Expectation(
        run_name="bclxl",
        description="Bcl-xL - Bak BH3",
        must=(
            Criterion(
                label="Bak の疎水残基（Leu78 / Ile81 / Ile85 のいずれか）",
                side="ligand",
                interactions=("Hydrophobic",),
            ),
        ),
        watch=(Criterion(label="Asp83 - Arg139 の塩橋", interactions=("Cationic", "Anionic")),),
        frame_verdicts=("GREEN", "AMBER"),
        notes=("剛直な界面なので frame_verdict の閾値の判断材料になる",),
    ),
}


def resolve_name(dir_name: str) -> str:
    """run ディレクトリの名前から期待値の鍵を引く。

    **接頭辞で引く。** 手で流した run は `trypsin_w` のような後置きが付いている
    ので、完全一致だと歴史的な run に当てられない。長い鍵を先に試す
    （`trypsin` より `trypsin_salt` のような鍵があれば、そちらを優先する）。
    """
    stem = dir_name.removeprefix("val100_")
    if stem in EXPECTATIONS:
        return stem
    for key in sorted(EXPECTATIONS, key=len, reverse=True):
        if stem.startswith(key):
            return key
    return stem


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        lines = [line for line in handle if not line.startswith("#")]
    return list(csv.DictReader(lines))


def versions_of(path: Path) -> str:
    """CSV の先頭コメントから解析・順位付けの版を読む。

    **どの版で出した表かを必ず出す。** `runs/` には修正前後の run が同名系統で
    並んでいて（`negative` は run 等重みのバグがあった頃の 0.870、`negative2` が
    修正後の 0.163）、**名前では区別できない**。実際にこちらが 3 回取り違えた。
    版を併記すれば、数字がどの実装から出たかが表の中で自己文書化される。

    **ただし版 1 の出力は版だけでは区別できない。** run 等重みの修正
    （最大占有率 0.870 → 0.163）が `ANALYSIS_VERSION` を上げずに入っていたので、
    版 1 はバグのある挙動と直した挙動の両方を指す。製品自身の規則
    （「数値が変わる変更なら版を上げる」`io/schema.py`）が守られていなかった
    実例であり、遡っては直せない。版 2 以降は上げている。
    """
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.startswith("#"):
                break
            if "analysis_version" in line:
                return line.lstrip("# ").strip()
    return "版の記録が無い（この仕組みより前の出力）"


def find_csvs(run_dir: Path) -> list[tuple[str, Path]]:
    found = []
    for csv_path in sorted(run_dir.glob("rows/*/exports/pharmacophores.csv")):
        found.append((csv_path.parents[1].name, csv_path))
    return found


def _describe(row: dict[str, str]) -> str:
    protein = f"{row.get('protein_resname', '')}{row.get('protein_resseq', '')}"
    ligand = f"{row.get('ligand_resname', '')}{row.get('ligand_resseq', '')}".strip()
    side = f" ↔ {ligand}" if ligand else ""
    return (
        f"rank {row.get('rank', '?'):>3} {row.get('tier', ''):<10} "
        f"{protein}{side} {row.get('interaction_type', '')} "
        f"occ={row.get('occupancy', '')[:5]} ci_lo={row.get('occupancy_ci95_lo', '') or '空'}"
    )


def check(expectation: Expectation, rows: list[dict[str, str]]) -> tuple[bool, list[str]]:
    """期待値と照合する。(通ったか, 行ごとの報告)。"""
    lines: list[str] = []
    core = [row for row in rows if row.get("tier") == "core"]
    ok = True

    basis = {row.get("reproducibility_basis", "(列が無い)") for row in rows}
    verdicts = {row.get("frame_verdict", "") for row in rows}
    lines.append(
        f"  行 {len(rows)} 件、core {len(core)} 件、"
        f"reproducibility_basis {sorted(basis)}、frame_verdict {sorted(verdicts)}"
    )

    if expectation.expect_no_core:
        if core:
            ok = False
            lines.append(f"  **失敗**: 陰性対照なのに core が {len(core)} 件ある")
            lines.extend(f"      {_describe(row)}" for row in core[:5])
        else:
            occupancies = [float(row.get("occupancy") or 0) for row in rows]
            top = max(occupancies) if occupancies else 0.0
            lines.append(f"  OK: core 0 件（最大占有率 {top:.3f}）")

    for criterion in expectation.must:
        hits = [row for row in core if criterion.matches(row)]
        if hits:
            lines.append(f"  OK   必須: {criterion.label}")
            lines.append(f"       {_describe(hits[0])}")
        else:
            ok = False
            near = [row for row in rows if criterion.matches(row)]
            lines.append(f"  **失敗** 必須が core に無い: {criterion.label}")
            if near:
                lines.append(f"       core 以外にはある: {_describe(near[0])}")
            else:
                lines.append("       そもそも 1 行も出ていない")

    for criterion in expectation.must_not:
        hits = [row for row in core if criterion.matches(row)]
        if hits:
            ok = False
            lines.append(f"  **失敗** 出てはいけないものが core にある: {criterion.label}")
            lines.extend(f"       {_describe(row)}" for row in hits[:3])
        else:
            near = [row for row in rows if criterion.matches(row)]
            suffix = f"（core 以外に {len(near)} 件: {_describe(near[0])}）" if near else ""
            lines.append(f"  OK   禁止: {criterion.label} は core に無い {suffix}")

    for criterion in expectation.watch:
        hits = [row for row in core if criterion.matches(row)]
        other = [row for row in rows if criterion.matches(row)]
        if hits:
            lines.append(f"  注目 core にある: {criterion.label} — {_describe(hits[0])}")
        elif other:
            lines.append(f"  注目 core に無い: {criterion.label} — {_describe(other[0])}")
        else:
            lines.append(f"  注目 出ていない: {criterion.label}")

    if expectation.frame_verdicts:
        bad = verdicts - set(expectation.frame_verdicts)
        if bad:
            ok = False
            lines.append(
                f"  **失敗** frame_verdict が {sorted(bad)}"
                f"（{' / '.join(expectation.frame_verdicts)} が期待）"
            )
        else:
            lines.append(f"  OK   frame_verdict {sorted(verdicts)}")

    # **プロトン化の曖昧さは必ず表示する。** 仮定が結果を支配する項目なので、
    # 失敗にはしないが見逃させない。
    flagged = [
        row for row in rows if str(row.get("ambiguous_protonation_nearby", "")).lower() == "true"
    ]
    lines.append(f"  注目 ambiguous_protonation_nearby が立った行: {len(flagged)} / {len(rows)}")

    for note in expectation.notes:
        lines.append(f"  （覚書）{note}")
    return ok, lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="*", type=Path, help="run ディレクトリ。")
    parser.add_argument("--list", action="store_true", help="期待値を一覧する。")
    parser.add_argument("--auto", action="store_true", help="runs/val100_* を全部見る。")
    arguments = parser.parse_args()

    if arguments.list:
        for name, expectation in EXPECTATIONS.items():
            print(f"{name:<9} {expectation.description}")
            for criterion in expectation.must:
                print(f"    必須 {criterion.label}")
            for criterion in expectation.must_not:
                print(f"    禁止 {criterion.label}")
            if expectation.expect_no_core:
                print("    必須 core が 0 件であること")
        return 0

    run_dirs = list(arguments.run_dirs)
    if arguments.auto:
        run_dirs.extend(sorted((ROOT / "runs").glob("val100_*")))
    if not run_dirs:
        print("run ディレクトリを渡すこと（--auto で runs/val100_* を全部）", file=sys.stderr)
        return 2

    failures: list[str] = []
    missing: list[str] = []
    for run_dir in run_dirs:
        name = resolve_name(run_dir.name)
        expectation = EXPECTATIONS.get(name)
        print(f"\n===== {name}: {expectation.description if expectation else '期待値が未登録'}")
        if expectation is None:
            print("  期待値が登録されていない（scripts/compare_validation.py に足すこと）")
            continue
        csvs = find_csvs(run_dir)
        if not csvs:
            missing.append(name)
            print("  出力がまだ無い")
            continue
        for row_id, csv_path in csvs:
            rows = read_rows(csv_path)
            ok, lines = check(expectation, rows)
            print(f"  [{row_id}] {csv_path}")
            print(f"  {versions_of(csv_path)}")
            for line in lines:
                print(line)
            if not ok:
                failures.append(f"{name}/{row_id}")

    print("\n===== まとめ")
    print(f"  照合した系: {len(run_dirs)}、出力が無い: {len(missing)}、**失敗: {len(failures)}**")
    if failures:
        print(f"  失敗した系: {', '.join(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
