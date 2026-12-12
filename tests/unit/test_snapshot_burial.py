"""リガンドが覆った受容体残基の面積（レビュー指摘 3 件）。

`Q_burial` の素の値であり、**検出の幾何を言い換えていない唯一の項**なので、
ここが壊れるとスコアが「幾何の読み方 3 つ」に退化する。

3 つの壊れ方を固定する:

1. **挿入コードが鍵から落ちる** — `A:10` と `A:10A` が同じ鍵になり上書きされる
2. **測った 0 を落とす** — 「埋没度 0」が「埋没度が不明」になり、再正規化で
   スコアが上がる
3. **`LIGAND_RESID_RANGE` が効かない** — 利用者が外した残基の遮蔽まで
   配位子の功績になる
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mdtraj")

from kagigata.analysis.burial import ligand_atoms_in_range, receptor_burial_a2

SRC = Path(__file__).resolve().parents[1] / "data" / "complex_touching.pdb"


def _load(path: Path):
    """PDB をそのまま読む。**水素は足さない**（SASA に水素は要らない）。

    `PDBFixer` を通さないので速く、挿入コードもそのまま残る。
    """
    from openmm.app import PDBFile

    pdb = PDBFile(str(path))
    return pdb.topology, pdb.positions


def _ligand_atoms(topology, chain_id: str = "B") -> np.ndarray:
    return np.array(
        [
            atom.index
            for atom in topology.atoms()
            if (atom.residue.chain.id or "A").strip() == chain_id
        ],
        dtype=int,
    )


def _with_insertion_code(path: Path) -> Path:
    """鎖 A の残基 11 を `10A` に付け替えた PDB。

    挿入コードを持つフィクスチャが無いので作る。OpenMM は残基の同一性を
    (resSeq, icode) で見るので、これで `A:10` と `A:10A` の 2 残基になる。
    実在する形である（抗体の CDR、キモトリプシン番号付け）。
    """
    out = []
    changed = 0
    for line in SRC.read_text(encoding="utf-8").splitlines(keepends=True):
        if line.startswith(("ATOM", "HETATM")) and line[21] == "A" and line[22:26] == "  11":
            line = line[:22] + "  10" + "A" + line[27:]
            changed += 1
        out.append(line)
    assert changed > 0, "付け替える残基が無い（フィクスチャが変わった）"
    path.write_text("".join(out), encoding="utf-8")
    return path


def test_an_insertion_code_is_its_own_residue(tmp_path: Path) -> None:
    """**`A:10` と `A:10A` を別の残基として数えること。**

    `mdtraj.Topology.from_openmm` は挿入コードを運ばない — 実測で mdtraj の
    残基には `insertionCode` 属性が**存在しない**（`getattr(..., "")` が常に空を
    返していた）。そのため 2 つの残基が同じ鍵になり、**あとに来た方が前の方を
    上書きして一方が消えていた**（実測で鍵 1 つ・面積 1 つだけ）。
    """
    topology, positions = _load(_with_insertion_code(tmp_path / "icode.pdb"))
    burial = receptor_burial_a2(topology, positions, _ligand_atoms(topology))

    assert "A:10" in burial, f"挿入コード無しの残基が無い（鍵: {sorted(burial)}）"
    assert "A:10A" in burial, f"挿入コード付きの残基が消えた（鍵: {sorted(burial)}）"
    assert burial["A:10"] != burial["A:10A"], "別の残基が同じ面積を持っている"


def test_every_receptor_residue_gets_a_key(tmp_path: Path) -> None:
    """**測った 0 を落とさない。**

    落とすと `burial_of` が「測っていない」を返し、`score_of` が残りの項で
    再正規化するので**スコアが上がる**（実測で 0.65 が 1.0 になった）。
    覆われていない接触は「埋没度 0 の接触」であって「埋没度が不明な接触」では
    ない。受容体残基の数と鍵の数が一致することで固定する。
    """
    topology, positions = _load(SRC)
    burial = receptor_burial_a2(topology, positions, _ligand_atoms(topology))

    receptor_residues = [
        residue for residue in topology.residues() if (residue.chain.id or "A").strip() != "B"
    ]
    assert len(burial) == len(receptor_residues)
    assert min(burial.values()) >= 0.0, "負の面積は Shrake–Rupley の誤差なので 0 に寄せる"
    assert max(burial.values()) > 0.0, "界面があるのに覆われた残基が無い"


def test_a_zero_is_not_the_same_as_unmeasured() -> None:
    """**0 はスコアを下げ、欠落はスコアを上げる。** 取り違えてはいけない。"""
    from kagigata.analysis.snapshot_score import burial_of, score_of
    from kagigata.config.schema import Config

    config = Config(resources={"gpu_ids": "6,7"})  # type: ignore[arg-type]
    row = {"protein_chain": "A", "protein_resseq": 10, "protein_icode": ""}

    measured_zero, area = burial_of(row, {"A:10": 0.0}, 40.0)
    assert measured_zero == 0.0
    assert area == 0.0

    unmeasured, _area = burial_of(row, {}, 40.0)
    assert unmeasured is None

    metrics = {"Q_geom": 1.0, "Q_strict": 1.0}
    with_zero = score_of({**metrics, "Q_burial": 0.0}, config)
    without = score_of(metrics, config)
    assert with_zero is not None and without is not None
    assert with_zero < without, "0 と欠落が同じ値になっている"


def test_the_resid_range_restricts_what_counts_as_the_ligand(tmp_path: Path) -> None:
    """**`LIGAND_RESID_RANGE` の外の残基は配位子ではない。**

    解析が配位子と見なすのは範囲内の残基だけなので（`analysis/grouping`）、
    鎖の全原子で面積を測ると**利用者が外した残基が覆った分まで配位子の功績に
    なる**（実測で A:13 が 110.87 Å²、範囲を当てると 38.93 Å²）。
    """
    topology, positions = _load(SRC)
    everything = _ligand_atoms(topology)

    restricted = ligand_atoms_in_range(topology, everything, (1, 10))
    assert 0 < len(restricted) < len(everything), "範囲が何も削っていない"
    # 両端を含む（`analysis/grouping` の判定と同じ）。
    by_index = {atom.index: atom for atom in topology.atoms()}
    kept = {int(by_index[int(index)].residue.id) for index in restricted}
    assert kept <= set(range(1, 11))
    assert 1 in kept and 10 in kept

    whole = receptor_burial_a2(topology, positions, everything)
    partial = receptor_burial_a2(topology, positions, restricted)

    # **範囲外の鎖の残基は受容体側に回る**（鍵が増える）。単離状態にも複合体
    # 状態にも在るので差には現れず、遮蔽だけが正しく効く。それらが接触の
    # タンパク質側として引かれることは無い（配位子鎖なので `analysis/grouping`
    # がリガンド側として扱う）。
    assert set(partial) > set(whole)
    assert any(key.startswith("B:") for key in set(partial) - set(whole))

    shared = set(whole) & set(partial)
    assert sum(partial[key] for key in shared) < sum(whole[key] for key in shared), (
        "範囲を当てても面積が変わらない"
    )
    for key in shared:
        assert partial[key] <= whole[key] + 1e-6, f"{key} で範囲を狭めたのに面積が増えた"


def test_no_range_means_the_whole_chain(tmp_path: Path) -> None:
    """範囲が無ければそのまま返す（対照）。"""
    topology, _positions = _load(SRC)
    everything = _ligand_atoms(topology)

    assert ligand_atoms_in_range(topology, everything, None) is everything
