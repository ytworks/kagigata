#!/usr/bin/env python3
"""検証系の入力を PDB から再現可能に作る。

    python examples/make_example.py --list
    python examples/make_example.py cdk2 hivpr bclxl

**なぜスクリプトなのか。** 先に作った例（トリプシン・MDM2・barnase）は
`input.csv` に箱の数字が直接書いてあるだけで、**その数字がどこから来たのかが
追えない**。箱の中心は結晶リガンドの重心なのか、目分量なのか、文献値なのか。
再現できない数字は検証の土台にならないので、ここでは導出を全部コードに置く。

## 何をするか

**低分子の系**: PDB を取り、結晶リガンドの重心を箱の中心にし、リガンドの
広がり ＋ 余白を箱の辺にする。リガンドと溶媒と凍結保護剤を落として
`receptor.pdb` を書く。

**PPI の系**: PDB を取り、タンパク質の鎖だけを残して `complex.pdb` を書く。

## SMILES を記憶で書かない

RCSB の `<code>_ideal.sdf` は結合次数を持つので、そこから正規 SMILES を導出する。
**プロトン化状態だけは判断であって導出ではない**ので、根拠（pKa）を `NOTES` に
書き、ここのコードにも残す（`PROTONATION` の表）。
"""

from __future__ import annotations

import argparse
import csv
import sys
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent

#: 落とす HETATM。溶媒・凍結保護剤・緩衝剤。
SOLVENT_RESNAMES = frozenset(
    {"HOH", "DOD", "SO4", "PO4", "GOL", "EDO", "PEG", "ACY", "ACT", "DMS", "MPD", "TRS", "EPE"}
)

#: 箱はリガンドの広がりにこれを足す（Å）。ポーズが面に押し付けられないための余白。
#: 小さすぎる箱はポケット定義がその切り詰めを引き継ぐ（計画 §1.1）。
BOX_MARGIN_A = 8.0

#: 箱の辺の下限（Å）。小さなリガンドでも探索の自由度を残す。
BOX_MIN_EDGE_A = 18.0

#: **プロトン化状態は判断である。** 導出ではないので根拠を併記する。
#: 値は「理想 SDF の SMILES に対して適用する置換」。空なら中性のまま。
PROTONATION: dict[str, tuple[str, str, str]] = {
    # スタウロスポリン: 糖環の N-メチルアミン（第二級）。報告 pKa は約 7.3-8.5 で、
    # pH 7.4 では大きくプロトン化している。CDK2 Asp86 とのイオン性接触は既知。
    "STU": ("CN[C@@H]1", "C[NH2+][C@@H]1", "第二級アミン pKa 約 7.3-8.5。pH 7.4 で protonated"),
}


@dataclass(frozen=True)
class SmallMoleculeExample:
    """低分子経路の検証系。"""

    name: str
    pdb_id: str
    ligand_resname: str
    receptor_chains: tuple[str, ...]
    note: str
    #: 期待する結果（`docs/validation.md` の突き合わせに使う）。
    expected: str = ""
    #: 導出した SMILES の代わりに使う SMILES（デコイ用）。
    #:
    #: **デコイは結晶に入っていない分子**なので、理想 SDF から導出できない。
    #: 箱と受容体は本物の系から取り、リガンドだけを差し替える。
    override_smiles: str = ""
    #: 導出した箱の辺の代わりに使う値。
    #:
    #: **対照は変数を 1 つだけにする。** 陰性対照では探索体積も揃えたいので、
    #: 比べる相手（`examples/trypsin`）と同じ辺を明示する。導出値は
    #: リガンドの広がりに依るので、分子が違えば僅かに変わってしまう。
    override_edges: tuple[float, float, float] | None = None

    @property
    def mode(self) -> str:
        return "small-molecule"


@dataclass(frozen=True)
class PpiExample:
    """PPI 経路の検証系。"""

    name: str
    pdb_id: str
    ligand_chains: tuple[str, ...]
    receptor_chains: tuple[str, ...]
    note: str
    expected: str = ""
    #: 残す HETATM の残基名（補因子・キャップ・非標準残基）。既定は全部落とす。
    #:
    #: **指定しないと消える。** C 末端アミド（`NH2`）を落とすと力場が当たらず、
    #: 非標準残基（`AIB`）を落とすとペプチドの内部に切断ができる。
    keep_hetatms: tuple[str, ...] = field(default_factory=tuple)
    #: 座標の出所。`opm` は配向済み（膜法線が z、膜中心が z=0）。
    #:
    #: **膜タンパク質は OPM から取る。** 組み込みの配向推定（2 手法の合意）は
    #: 7RGP で 17.4 度違って一致しない（実測）。合意しない配向で膜を入れると
    #: タンパク質が貫通しないまま平衡化が進むので、配向済みの座標を渡す。
    source: str = "rcsb"
    #: 膜系か。`config.yaml` を書き出す。
    membrane: bool = False

    @property
    def mode(self) -> str:
        return "ppi"


#: 計画 §14 の検証系のうち、まだ入力を作っていないもの。
EXAMPLES: dict[str, SmallMoleculeExample | PpiExample] = {
    "cdk2": SmallMoleculeExample(
        name="cdk2",
        pdb_id="1AQ1",
        ligand_resname="STU",
        receptor_chains=("A",),
        note=(
            "CDK2（1AQ1）+ スタウロスポリン。ATP 競合阻害剤の陽性対照（計画 §14）。"
            "SMILES は理想 SDF から導出し、糖環の第二級アミンを pH 7.4 の "
            "protonated 形にしてある（pKa 約 7.3-8.5）"
        ),
        expected=(
            "ヒンジ主鎖（Leu83）との H 結合が core。背面ポケットの疎水接触。"
            "protonated アミンと Asp86 のイオン性接触"
        ),
    ),
    "hivpr": SmallMoleculeExample(
        name="hivpr",
        pdb_id="2IEN",
        ligand_resname="017",
        receptor_chains=("A", "B"),
        note=(
            "HIV-1 プロテアーゼ二量体（2IEN）+ ダルナビル。計画 §14。"
            "ダルナビルは塩基性基を持たないので中性（アニリンの NH2 はスルホンアミドで"
            "活性化され pKa が低い）。**触媒 Asp25/Asp25' は片方がプロトン化しているのが"
            "通説だが、PDBFixer は pH 7.4 で両方を脱プロトン化する**。"
            "プロトン化は仮定であって結果ではないので、"
            "ambiguous_protonation_nearby に出ることを確かめる系でもある"
        ),
        expected="Asp25/Asp25' への二座 H 結合。Val82/Ile84 の疎水接触",
    ),
    "decoy": SmallMoleculeExample(
        name="decoy",
        pdb_id="3PTB",
        ligand_resname="BEN",
        receptor_chains=("A",),
        # **ベンザミジンの電荷だけを外した分子を同じサイトに入れる。**
        # 骨格は同じで、アミジニウム（+1）がアミド（中性）になっている。
        override_smiles="NC(=O)c1ccccc1",
        # 比べる相手（examples/trypsin）と同じ箱。変数をリガンドだけにする。
        override_edges=(20.0, 20.0, 20.0),
        note=(
            "低分子の陰性対照（計画 §14）。トリプシン S1 に**ベンズアミド**を"
            "ドッキングする。ベンザミジンと骨格は同じで、アミジニウム（+1）が"
            "アミド（中性）になっているだけ。**形ではなく電荷が効いていることを"
            "分離する対照**なので、Asp189 の塩橋（`Cationic`/`PosIonizable`）が"
            "core に出てはいけない。出たら、今日入れた形式電荷の処理か ProLIF の"
            "イオン性判定が形だけで成立している疑いがある"
        ),
        expected=(
            "Asp189 の塩橋が core に出ないこと。疎水・芳香の接触は出てよい"
            "（骨格は同じなので）"
        ),
    ),
    "bclxl": PpiExample(
        name="bclxl",
        pdb_id="1BXL",
        ligand_chains=("B",),
        receptor_chains=("A",),
        note=(
            "Bcl-xL（鎖 A）- Bak BH3 ペプチド（鎖 B）。計画 §14。"
            "h1-h4 の疎水残基と Asp83-Arg139 の塩橋が期待値。"
            "剛直な界面なので frame_verdict の閾値の検討にも使える"
        ),
        expected="Bak Leu78 / Ile81 / Ile85 の疎水サブサイト。Asp83-Arg139 の塩橋",
    ),
    "7jqd": PpiExample(
        name="7jqd",
        pdb_id="7JQD",
        ligand_chains=("B",),
        receptor_chains=("A",),
        # **キャップを残す。** 落とすと C 末端が COO- になり、ペプチドの
        # 電荷が 1 変わって力場テンプレートにも当たらない。
        keep_hetatms=("NH2",),
        note=(
            "PAC1R 細胞外ドメイン（鎖 A）- ペプチド拮抗薬 Peptide-43（鎖 B、"
            "38 残基、C 末端アミド）。X 線 2.70 Å。**鎖 A は A43-A52 が未観測**で、"
            "A42.C-A53.N が 11.66 Å 離れている（調製が鎖を分ける。切断端は"
            "ペプチドから 18-20 Å なので荷電末端になる）。ジスルフィドは 5 本"
            "（A34-A63 / A54-A97 / A77-A113 / B1-B5 / B14-B27）。"
            "MD_NS と REPLICAS を空にしてあるのは、既定（100 ns x 1）で流し、"
            "試走では --ns で上書きできるようにするため"
        ),
        expected=(
            "ペプチドの N 末端側ループ（Cys1-Cys5）と ECD 溝の接触が core。"
            "未観測の A43-A52 の領域は「接触が無い」ではなく「測れない」"
        ),
    ),
    "glp1r_tirzepatide": PpiExample(
        name="glp1r_tirzepatide",
        pdb_id="7RGP",
        source="opm",
        membrane=True,
        ligand_chains=("P",),
        receptor_chains=("R",),
        # **AIB を残す。** 落とすとチルゼパチドの 2 番と 13 番が欠けて
        # ペプチドの内部に切断が 2 つできる。pdbfixer が ALA に置換する。
        keep_hetatms=("AIB",),
        note=(
            "GLP-1R（鎖 R）- チルゼパチド（鎖 P、31 残基がモデルされている）。"
            "cryo-EM 2.9 Å、OPM の配向済み座標。**G タンパク質（鎖 A/B/G）と "
            "Nb35（鎖 N）は外してある** — 界面はペプチドと受容体なので。"
            "**Aib2 と Aib13 は pdbfixer が Ala に置換する**（ff14SB に AIB の"
            "テンプレートが無い）。置換は provenance に出る。"
            "脂肪酸リンカーはこの構造にモデルされていない。"
            "鎖 R に切断が 3 件（9.6 / 14.3 / 14.6 Å）あり、**R128/R136 の切断端は"
            "ペプチドから 6.9 Å** なので中性キャップ（ACE / NME）が付く"
        ),
        expected=(
            "ペプチド N 末端側（Tyr1-Thr5）が TM コアに入る接触が core。"
            "Aib2 は Ala になっているので、その位置の疎水フィーチャは実物と違い得る"
        ),
    ),
    "gipr_tirzepatide": PpiExample(
        name="gipr_tirzepatide",
        pdb_id="7RBT",
        source="opm",
        membrane=True,
        ligand_chains=("P",),
        receptor_chains=("R",),
        keep_hetatms=("AIB",),
        note=(
            "GIPR（鎖 R）- チルゼパチド（鎖 P、32 残基がモデルされている）。"
            "cryo-EM 3.08 Å、OPM の配向済み座標。G タンパク質と Nb35 は外してある。"
            "**無関係の低分子 41Y（受容体に接触、ペプチドから 9.6 Å）は力場に"
            "テンプレートが無いので落ちる** — 記録は provenance に出る。"
            "Aib2 / Aib13 は Ala に置換される。鎖 R の切断は 1 件（9.7 Å）で"
            "ペプチドから 33.7 Å なので荷電末端になる"
        ),
        expected=(
            "ペプチド N 末端側（Tyr1-Thr5）が TM コアに入る接触が core。"
            "GLP-1R 系と同じペプチドなので、両系で共通する接触は受容体選択性の"
            "議論に使える（片方だけに出る接触が選択性の候補）"
        ),
    ),
}

#: 膜系の設定。**`md.backend` を openmm にする。** 設定検証が膜 + cuPotential を
#: 拒否する（cuPotential 0.3.5 が膜系で `CUDA_ERROR_LAUNCH_FAILED (719)`）。
#: 配向は `input` — OPM の座標は既に膜法線が z・膜中心が z=0 で、組み込みの
#: 推定は 7RGP で 2 手法が 17.4 度違って一致しない（実測）。
MEMBRANE_CONFIG = """\
# `examples/make_example.py` が書いた。膜系の最小の設定。
membrane:
  # 自動判定はしないので明示する。
  enabled: true
  # OPM の座標は配向済み（膜法線が z、膜中心が z=0）。組み込みの推定は
  # 7RGP で 2 手法が 17.4 度違って合意しない（実測）ので、推定させない。
  orientation: input
md:
  # 設定の検証が膜 + cuPotential を拒否する（実測で膜系の平衡化が
  # CUDA_ERROR_LAUNCH_FAILED で落ちる）。膜系は stock OpenMM で流す。
  backend: openmm
"""


#: 座標の出所。`opm` は膜に対して配向済み（膜法線が z、膜中心が z=0）で、
#: 膜の厚みを示す `DUM` 原子が入っている（空白の鎖 ID なので鎖の選択で落ちる）。
SOURCES = {
    "rcsb": "https://files.rcsb.org/download/{upper}.pdb",
    "opm": "https://opm-assets.storage.googleapis.com/pdb/{lower}.pdb",
}


def fetch(pdb_id: str, destination: Path, source: str = "rcsb") -> Path:
    """PDB を取る。既にあれば取り直さない。"""
    path = destination / f"{pdb_id}.{source}.pdb"
    if path.exists():
        return path
    destination.mkdir(parents=True, exist_ok=True)
    template = SOURCES.get(source)
    if template is None:
        raise SystemExit(f"{pdb_id}: 知らない出所 {source}（{', '.join(SOURCES)}）")
    url = template.format(upper=pdb_id.upper(), lower=pdb_id.lower())
    print(f"  取得 {url}", file=sys.stderr)
    urllib.request.urlretrieve(url, path)
    return path


def ligand_smiles(code: str, destination: Path) -> str:
    """理想 SDF から正規 SMILES を導出し、必要ならプロトン化を当てる。"""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    path = destination / f"{code}_ideal.sdf"
    if not path.exists():
        url = f"https://files.rcsb.org/ligands/download/{code}_ideal.sdf"
        print(f"  取得 {url}", file=sys.stderr)
        urllib.request.urlretrieve(url, path)
    molecule = next(iter(Chem.SDMolSupplier(str(path), removeHs=True)), None)
    if molecule is None:
        raise SystemExit(f"{code}: 理想 SDF を RDKit が読めない")
    smiles = Chem.MolToSmiles(molecule)

    change = PROTONATION.get(code)
    if change is None:
        return smiles
    pattern, replacement, reason = change
    if pattern not in smiles:
        raise SystemExit(
            f"{code}: プロトン化の置換元 {pattern!r} が導出した SMILES に無い"
            f"（{smiles}）。RCSB の理想構造が変わった可能性がある"
        )
    protonated = smiles.replace(pattern, replacement, 1)
    # 置換後も分子として読めることを確かめる（壊れた SMILES を書かない）。
    if Chem.MolFromSmiles(protonated) is None:
        raise SystemExit(f"{code}: プロトン化後の SMILES が読めない: {protonated}")
    print(f"  {code}: プロトン化を当てた（{reason}）", file=sys.stderr)
    return protonated


def _atom_lines(pdb_path: Path) -> list[str]:
    """最初の MODEL の ATOM/HETATM 行だけを返す。

    **NMR 構造は複数モデルを持つ。** 連結したまま使うと、同じ原子が何度も
    出てきて系の組み立てが壊れる（膜の検証で実測で踏んだ）。
    """
    lines: list[str] = []
    for line in pdb_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("ENDMDL"):
            break
        if line.startswith(("ATOM", "HETATM")):
            lines.append(line)
    return lines


def ligand_box(
    pdb_path: Path, resname: str
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """結晶リガンドの重心と、その広がり＋余白の箱。

    **箱の中心を結晶リガンドの重心にする。** 目分量ではなく導出なので、
    別の人が同じ数字を出せる。
    """
    points = [
        (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        for line in _atom_lines(pdb_path)
        if line.startswith("HETATM") and line[17:20].strip() == resname
    ]
    if not points:
        raise SystemExit(f"{pdb_path.name}: リガンド {resname} が見つからない")
    centre = tuple(sum(axis) / len(points) for axis in zip(*points, strict=True))
    extent = tuple(
        max(axis) - min(axis) + BOX_MARGIN_A * 2 for axis in zip(*points, strict=True)
    )
    edges = tuple(max(BOX_MIN_EDGE_A, round(value, 1)) for value in extent)
    return tuple(round(value, 2) for value in centre), edges  # type: ignore[return-value]


def write_receptor(pdb_path: Path, out_path: Path, chains: tuple[str, ...]) -> int:
    """タンパク質だけの受容体 PDB を書く。リガンドと溶媒を落とす。"""
    kept = [
        line
        for line in _atom_lines(pdb_path)
        if line.startswith("ATOM")
        and line[21] in chains
        and line[17:20].strip() not in SOLVENT_RESNAMES
    ]
    out_path.write_text("\n".join(kept) + "\nEND\n", encoding="utf-8")
    return len(kept)


def write_complex(
    pdb_path: Path, out_path: Path, chains: tuple[str, ...], keep_hetatms: tuple[str, ...]
) -> int:
    """複合体 PDB を書く（PPI 用）。指定した鎖のタンパク質と、残す補因子だけ。"""
    kept: list[str] = []
    for line in _atom_lines(pdb_path):
        if line[21] not in chains:
            continue
        resname = line[17:20].strip()
        if line.startswith("ATOM") and resname not in SOLVENT_RESNAMES:
            kept.append(line)
        elif line.startswith("HETATM") and resname in keep_hetatms:
            kept.append(line)
    out_path.write_text("\n".join(kept) + "\nEND\n", encoding="utf-8")
    return len(kept)


def build(example: SmallMoleculeExample | PpiExample, cache: Path) -> dict[str, object]:
    """1 つの検証系の入力を作る。"""
    print(f"== {example.name}（{example.pdb_id}）", file=sys.stderr)
    source = getattr(example, "source", "rcsb")
    pdb_path = fetch(example.pdb_id, cache, source)
    out_dir = ROOT / example.name
    out_dir.mkdir(parents=True, exist_ok=True)

    if isinstance(example, SmallMoleculeExample):
        if example.override_smiles:
            smiles = example.override_smiles
            print(f"  SMILES を差し替え（デコイ）: {smiles}", file=sys.stderr)
        else:
            smiles = ligand_smiles(example.ligand_resname, cache)
        centre, edges = ligand_box(pdb_path, example.ligand_resname)
        if example.override_edges is not None:
            edges = example.override_edges
            print(f"  箱の辺を揃えた（対照のため）: {edges}", file=sys.stderr)
        n_atoms = write_receptor(pdb_path, out_dir / "receptor.pdb", example.receptor_chains)
        row = {
            "ID": example.name,
            "PDB": f"examples/{example.name}/receptor.pdb",
            "SMILES": smiles,
            "X": centre[0],
            "Y": centre[1],
            "Z": centre[2],
            "DX": edges[0],
            "DY": edges[1],
            "DZ": edges[2],
            "NOTES": example.note,
        }
        print(
            f"  受容体 {n_atoms} 原子、箱 中心 {centre} 辺 {edges}（結晶リガンドの重心と広がり）",
            file=sys.stderr,
        )
    else:
        n_atoms = write_complex(
            pdb_path,
            out_dir / "complex.pdb",
            tuple(example.ligand_chains) + tuple(example.receptor_chains),
            example.keep_hetatms,
        )
        row = {
            "ID": example.name,
            "PDB": f"examples/{example.name}/complex.pdb",
            "LIGAND_CHAINS": ",".join(example.ligand_chains),
            "RECEPTOR_CHAINS": ",".join(example.receptor_chains),
            "NOTES": example.note,
        }
        print(f"  複合体 {n_atoms} 原子（出所 {source}）", file=sys.stderr)
        if example.membrane:
            (out_dir / "config.yaml").write_text(MEMBRANE_CONFIG, encoding="utf-8")
            print("  config.yaml を書いた（膜 + stock OpenMM + 配向は input）", file=sys.stderr)

    with (out_dir / "input.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    return {"name": example.name, "mode": example.mode, "expected": example.expected}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help="作る系の名前。省くと全部。")
    parser.add_argument("--list", action="store_true", help="作れる系を一覧する。")
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path("/tmp/kagigata-pdb-cache"),
        help="PDB と理想 SDF の置き場。",
    )
    arguments = parser.parse_args()

    if arguments.list:
        for name, example in EXAMPLES.items():
            print(f"{name:<8} {example.mode:<15} {example.pdb_id}  {example.expected}")
        return 0

    wanted = arguments.names or list(EXAMPLES)
    unknown = [name for name in wanted if name not in EXAMPLES]
    if unknown:
        print(f"知らない系: {', '.join(unknown)}（--list で一覧）", file=sys.stderr)
        return 2

    for name in wanted:
        build(EXAMPLES[name], arguments.cache)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
