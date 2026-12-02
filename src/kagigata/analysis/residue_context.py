"""残基が入力 PDB のどこに座っているか。

`annotate` が「正直さのための列」を埋めるのに使う文脈をここに集める:

- **末端** — ペプチド末端のほつれは偽の一過性相互作用を生む。入力の鎖の先頭と
  末尾だけでなく、**未観測の領域で切れた端**も末端である（調製がそこで鎖を
  分けるので、実際に荷電末端かキャップが付く）。
- **滴定可能な残基** — プロトン化は結果ではなく仮定なので、印にする。
- **原子対応が曖昧でない run** — 補完の証拠に使える run の選別。

`annotate.py` から切り出した（1 モジュール 600 行の上限に当たったため）。
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from .residue_metrics import residue_key

#: 末端の候補から外す残基（水とイオン）。ポリマーの一部ではない。
SOLVENT_RESNAMES = frozenset({"HOH", "WAT", "TIP3", "DOD", "NA", "CL", "K", "MG", "ZN", "CA"})

#: プロトン化状態が pH と環境で変わり得る残基。**仮定であることを印にする。**
TITRATABLE_RESNAMES = frozenset({"HIS", "HID", "HIE", "HIP", "ASP", "GLU", "CYS", "LYS", "TYR"})


def residue_context(
    run: Any,
    chain_of: Callable[[Any], str],
    identity_of: dict[int, tuple[str, int, str, str, str]] | None = None,
) -> tuple[set[str], set[str]]:
    """(末端残基, 滴定可能な残基)。鍵は `residue_key`（挿入コードまで）。"""
    try:
        import MDAnalysis as mda

        universe = mda.Universe(str(run.topology))
    except Exception:  # pragma: no cover
        return set(), set()

    # **残基単位で決める。** レビュー指摘 [P2]: 原子ごとに整数番号の辞書を
    # 上書きしていたので、
    #
    # - 重原子のみの入力 PDB に水素を補った系では、**補完水素に原子対応が
    #   無い**ため TYR113A の水素が空の挿入コードの `113` に帰属し、同じ
    #   LEU113–PHE501 接触の `ambiguous_protonation_nearby` が false → true に
    #   なった、
    # - N 末端 PHE501 の次の残基を 501A にすると、PHE501 の `terminal_residue`
    #   が true → false になった（整数番号の辞書が上書きされた）。
    #
    # だから (a) 残基の帰属は**その残基の中で対応が確定した重原子**から決め、
    # (b) 滴定性は残基単位で記録し、(c) 末端は入力側の残基の並び（鎖ごとに
    # 符号付き番号と挿入コードで並べる）で決める。
    residues_by_chain: dict[str, dict[str, tuple[int, str, str]]] = {}
    titratable: set[str] = set()
    for residue in getattr(universe, "residues", ()) or ():
        key = residue_key_in_residue(next(iter(residue.atoms)), identity_of, chain_of)
        chain = chain_of(residue.atoms[0])
        resseq, icode = int(getattr(residue, "resid", 0)), ""
        if identity_of:
            found = next(
                (
                    identity_of[int(atom.index)]
                    for atom in residue.atoms
                    if int(atom.index) in identity_of
                ),
                None,
            )
            if found is not None:
                chain, resseq, icode = found[0], found[1], found[2]
        residues_by_chain.setdefault(chain, {})[key] = (resseq, icode, key)
        if str(residue.atoms[0].resname).strip().upper() in TITRATABLE_RESNAMES:
            titratable.add(key)

    # **末端は入力 PDB の鎖の残基の出現順で決める。**
    #
    # レビュー指摘 [P2]: 残基番号の大小で決めていたので、内部の L:LEU506 を
    # -1 に再採番すると、その LEU が末端と表示され、実際の N 末端 PHE501 に
    # 接触する行は末端でなくなった。入力の鎖端は変わっていない。
    #
    # **切り出しの端は末端にしない。** 部分集合の端はペプチド末端ではないので、
    # 同じフラグにすると実際の末端を誤って表示する（同指摘）。
    terminals = input_chain_terminals(run)
    return terminals, titratable


def chain_break_termini(run: Any, chain_break_a: float | None) -> set[str]:
    """未観測の領域で鎖が切れている箇所の、両側の残基の鍵。

    **閾値は調製と同じものを渡す。** 既定値で代用すると、閾値を変えた run で
    印と実際の分割が食い違う。渡されなければ何も印を付けない（嘘をつかない）。

    検出は `inputs/structure.py` の実装を使う（調製・入力検証と同じ 1 つ）。
    """
    if chain_break_a is None:
        return set()
    frame = getattr(run, "input_frame", None)
    if frame is None:
        return set()
    from ..inputs.structure import find_chain_breaks, read_source_residues

    try:
        residues, _n_models = read_source_residues(frame.input_pdb)
    except (OSError, ValueError):
        return set()
    found: set[str] = set()
    for left_index, right_index, _distance in find_chain_breaks(residues, chain_break_a):
        for residue in (residues[left_index], residues[right_index]):
            found.add(residue_key(residue.chain, residue.seq, residue.icode.strip()))
    return found


def input_chain_terminals(run: Any) -> set[str]:
    """入力 PDB の各鎖の N / C 末端残基の鍵。読めなければ空。

    番号ではなく**ファイル中の出現順**で決める（PDB の残基は鎖ごとに
    連結の順に並ぶ。wwPDB の ATOM / TER の定義）。
    """
    frame = getattr(run, "input_frame", None)
    if frame is None:
        return set()
    # **ポリマー区間だけを見る。** レビュー指摘 [P2]: すべての ATOM / HETATM を
    # 見ていたので、`TER` の後に同じ鎖 ID の結晶水を 1 個足すだけで、真の C 末端
    # ASN121 から末端フラグが消えた。wwPDB では `TER` がポリマー鎖の終わりを
    # 示すので、鎖ごとに**最初の `TER` まで**を見て、結晶水・遊離分子は候補から
    # 外す（修飾アミノ酸は `TER` より前にあるので残る）。
    try:
        lines = Path(frame.input_pdb).read_text(encoding="utf-8").splitlines()
    except (OSError, ValueError):
        return set()
    order: dict[str, list[tuple[int, str]]] = {}
    closed: set[str] = set()
    for line in lines:
        if line.startswith("TER"):
            chain = line[21:22].strip() or "A"
            closed.add(chain)
            continue
        if not line.startswith(("ATOM", "HETATM")):
            continue
        chain = line[21:22].strip() or "A"
        if chain in closed:
            continue  # ポリマーの後に来る水・遊離分子
        resname = line[17:20].strip().upper()
        if resname in SOLVENT_RESNAMES:
            continue
        try:
            resseq, icode = int(line[22:26]), line[26:27].strip()
        except ValueError:
            continue
        residues = order.setdefault(chain, [])
        # 出現順に残基を並べる（同じ残基が続く行は足さない）。
        if (resseq, icode) not in residues:
            residues.append((resseq, icode))
    found: set[str] = set()
    for chain, residues in order.items():
        if not residues:
            continue
        found.add(residue_key(chain, residues[0][0], residues[0][1]))
        found.add(residue_key(chain, residues[-1][0], residues[-1][1]))
    return found


def runs_with_trusted_map(runs: list[Any]) -> list[Any]:
    """原子対応が**曖昧でない** run を全部返す。無ければ空。

    `runner/restore.py` が `provenance` に残す記録で判断する。対応表
    （`subset_atoms.json`）を継いだ run は全原子が一意に対応する。鍵で
    引き直した run は曖昧な原子があり得るので、補完の証拠には使わない。

    **どの run も捨てない。** 証拠の束ね方は `annotate` 側で、run ごとに
    「その run の記録で確定できた分」を論理和にする（`_rebuilt_residues`）。

    レビュー指摘 [P2]（16 巡目）: 所属を記録した run（`prep_residues`）を
    優先する実装にしたので、**v2 が 1 本あると v1 を丸ごと除いた**。保存範囲は
    run ごとに違ってよいので（10 Å の v1 は 782 原子で `R:LEU113` を含み、
    2.5 Å の v2 は 626 原子で含まない）、v2 がその残基を保存していないことは
    「v1 の CD1 が入力 PDB で観測された」根拠にならない。実測 — v1 単独では
    `R:LEU113–L:PHE501` が `rebuilt_region=True` なのに、統合すると両順序で
    False になった。優先ではなく**各 run の確定分の論理和**にする。
    """
    found: list[Any] = []
    for run in runs:
        frame = getattr(run, "input_frame", None)
        if frame is None:
            continue
        provenance = getattr(frame, "provenance", {}) or {}
        if int(provenance.get("n_subset_ambiguous") or 0):
            continue
        if "subset_atoms.json" in str(provenance.get("note") or ""):
            found.append(run)
    return found


def residue_key_in_residue(
    atom: Any,
    identity_of: dict[int, tuple[str, int, str, str, str]] | None,
    chain_of: Callable[[Any], str],
) -> str:
    """その原子の残基の鍵。**残基内の対応が付いた原子**から引く。

    補われた原子（対応が無い）自身からは挿入コードが分からないので、同じ
    残基の他の原子を見る。どれも対応していなければトポロジの番号に落ちる。
    """
    if identity_of:
        for sibling in getattr(getattr(atom, "residue", None), "atoms", ()) or ():
            found = identity_of.get(int(getattr(sibling, "index", -1)))
            if found is not None:
                chain, resseq, icode, _resname, _name = found
                return residue_key(chain, resseq, icode)
    return residue_key(chain_of(atom), int(getattr(atom, "resid", 0)))


__all__ = [
    "SOLVENT_RESNAMES",
    "TITRATABLE_RESNAMES",
    "chain_break_termini",
    "input_chain_terminals",
    "residue_context",
    "residue_key_in_residue",
    "runs_with_trusted_map",
]
