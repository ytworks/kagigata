"""出力の「正直さのための列」を埋める。

**複合スコアだけが残らないようにする**のがここの役目である（計画 §1.3、
`docs/protocol.md`）。利用者は `score` を因果的に読むので、「この数字をどこまで
信じてよいか」を列で添える:

- 座標系の品質（`local_frame_rmsd`、`protein_in_rigid_core`）
- 入力の構造が語っていない場所（`rebuilt_region`）
- 設計上の意味が変わる区別（`backbone_mediated`）
- 偽の一過性相互作用の source（`terminal_residue`）
- 結果ではなく仮定であるもの（`ambiguous_protonation_nearby`）
- 上記の要約（`flags`）

`stages/analyze.py` から切り出した（1 モジュール 600 行の上限に当たったため）。
MDAnalysis の原子の読み方（鎖 ID や元素の取り方）は呼び出し側から関数で渡す —
あれは軌道の読み方の都合で、この層の関心ではない。
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..frame.rigidcore import RigidCore
from ..pharm.mapping import DirectionKind, mapping_for
from ..pharm.points import mean_direction
from .rank import GroupedObservations
from .residue_metrics import BACKBONE_ATOM_NAMES, residue_key


def summarise_directions(group: GroupedObservations, kind: DirectionKind) -> dict[str, Any]:
    """束の方向をまとめる。種類に応じた平均を使う。

    **`axial`（環法線）は単純なベクトル平均をしてはいけない** — 裏返る環が
    打ち消し合ってゼロになる。配向テンソルの主軸を取る（`pharm/points.py`）。
    """
    import numpy as np

    if not group.directions:
        return {}
    axis, cone = mean_direction(np.array(group.directions), kind)
    if axis is None:
        return {"dir_cone_halfangle_deg": cone}
    return {
        "direction_x": round(float(axis[0]), 4),
        "direction_y": round(float(axis[1]), 4),
        "direction_z": round(float(axis[2]), 4),
        "dir_cone_halfangle_deg": cone,
    }


def annotate(
    ranked: list[Any],
    core: RigidCore,
    diagnostics: dict[str, Any],
    first_run: Any,
    chain_of: Callable[[Any], str],
    element_of: Callable[[Any], str],
    runs: list[Any] | None = None,
    chain_break_a: float | None = None,
) -> None:
    """束に依らない列を後から埋める。

    **「正直さのための列」がここに入る**（計画 §1.3）。方向・座標系の品質・
    剛直コアに入っているか・補われた領域かは、どれも「この数字をどこまで信じて
    よいか」を読者に伝えるためのもので、無いと複合スコアだけが残る。
    """
    core_residues = set(core.residues)
    # フレームごとの fit RMSD は run ごとに出ている。**最悪の run の値を使う。**
    # 平均にすると、1 本だけ座標系が怪しい run が薄まって見えなくなる。
    local_frame_rmsd = max(
        (float(value.get("mean_a") or 0.0) for value in diagnostics.values()), default=0.0
    )
    # **残基の同定は入力 PDB から取る**（トポロジ側は挿入コードを持たない）。
    identity_of: dict[int, tuple[str, int, str, str, str]] = {}
    if getattr(first_run, "input_frame", None) is not None:
        from ..frame.inputframe import identities_by_topology_atom

        try:
            identity_of = identities_by_topology_atom(first_run.input_frame)
        except (OSError, ValueError):
            identity_of = {}
    # **補完の判定には、対応表に裏づけられた run を使う。**
    #
    # レビュー指摘 [P2]: 先頭レプリカの対応表に原子が無いことを「調製で重原子を
    # 補った証拠」にしていたので、旧形式（対応表が無く対応が曖昧）のレプリカを
    # 先にするだけで `rebuilt_region` が付いた（入力重原子も調製内容も同じ）。
    # 曖昧な run は証拠にしない。どの run も裏づけられなければ印を付けない。
    #
    # **採用した run を全部見て、確定した分を入力残基 ID で束ねる。**
    # レビュー指摘 [P2]: 裏づけのある run の**先頭 1 本**で決めていたので、
    # 原子番号表だけの旧形式 v1 を先に読むと、v2 が確定している補完 SG の印が
    # 消えた（実測: `R:CYS106A–L:CYS507` の行が v2→v1 で True、v1→v2 で
    # False。後者は `rebuilt_region=True` が 0 行）。
    #
    # **run を選ばず、確定分だけを足す。** 同指摘（16 巡目）: 所属を記録した
    # run を優先したので、保存範囲の狭い v2 が 1 本あると、v1 だけが保存して
    # いる `R:LEU113` の補完が消えた（v1 単独では True）。保存範囲は run ごとに
    # 違ってよく、**保存していないことは観測の根拠ではない**。各 run で
    # 確定できた分（v2 は調製記録、v1 は所属が一意な重原子だけ）を足す。
    rebuilt: set[str] = set()
    for trusted in _runs_with_trusted_map(runs if runs is not None else [first_run]):
        rebuilt |= _rebuilt_residues(trusted, chain_of, element_of, identity_of)
    terminals, titratable = _residue_context(first_run, chain_of, identity_of)
    # **切断で生まれた末端も末端として扱う。** `_input_chain_terminals` は入力の
    # 鎖の先頭と末尾しか見ないので、未観測の領域で切れた端が漏れる。調製は
    # そこで鎖を分けるので、実際にはペプチド末端（荷電末端か中性キャップ）になる。
    break_termini = _chain_break_termini(first_run, chain_break_a)
    terminals = terminals | break_termini

    for item in ranked:
        mapping = mapping_for(item.group.interaction)
        item.metrics.update(summarise_directions(item.group, mapping.direction))
        # **ポーズの挙動を列に出す。** 棄却はしないので、読み手がこの数字を見て
        # 自分で重みを付ける（計画 §5）。その行に寄与した run の**最悪値**。
        item.metrics.update(_pose_behaviour(item.group, diagnostics))
        # **下位種を出す。** `FaceToFace` と `EdgeToFace` は環の置き方が違うので、
        # 潰すと設計指示が失われる（計画 §1.3）。合成版の `PiStacking` を使わず
        # 下位種を別の相互作用として取っているので、ここに写すだけでよい。
        item.metrics["interaction_subtype"] = mapping.subtype
        item.metrics["local_frame_rmsd"] = round(local_frame_rmsd, 4)
        # **挿入コードまで入れた残基 ID で引く。** レビュー指摘 [P1]:
        # 鎖と整数番号だけで引いていたので、`113` の値が `113A` の行に付いた
        # （実測: 実際に動いた側鎖の RMSF 1.0026 Å が 0.0048 Å に見え、
        # プロトン化注意フラグも反転した）。
        residue = residue_key(
            item.group.protein_chain, item.group.protein_resseq, item.group.protein_icode
        )
        item.metrics["protein_in_rigid_core"] = residue in core_residues
        item.metrics["rebuilt_region"] = residue in rebuilt
        # **側鎖の揺らぎ。** run をまたいで平均する（run 等重み）。
        # 主鎖が剛直でも側鎖が揺れていれば、その点を設計の制約として使うときの
        # 意味が変わる。`rmsf`（点の揺らぎ）とは別の量である。
        item.metrics["protein_sidechain_rmsf"] = _sidechain_rmsf_of(
            diagnostics,
            item.group.protein_chain,
            item.group.protein_resseq,
            item.group.protein_icode,
        )
        flags: list[str] = []
        # **ポーズが報告用の閾値を超えた run から出た行。** 行は消さない
        # （計画 §5）。読み手が測定値の列と併せて判断するための印である。
        if item.metrics.pop("_pose_drifted", False):
            flags.append("pose_drifted")
        if item.metrics.get("frame_verdict") == "RED":
            flags.append("frame_unreliable")
        if residue in rebuilt:
            flags.append("rebuilt_region")
        # **入力 PDB の残基に帰属できていない接触。** 旧軌道で対応表が無く、
        # 挿入コードの違う残基を区別できないときに出る（レビュー指摘 [P1]）。
        if getattr(item.group, "identity_unresolved", False):
            flags.append("identity_unresolved")
        if not item.cluster.localized:
            flags.append("not_localized")
        if item.metrics.get("occupancy_ci95_lo") in (None, ""):
            flags.append("no_ci_low_n_eff")
        if (
            item.metrics.get("censored_fraction") not in (None, "")
            and float(item.metrics.get("censored_fraction") or 0.0) > 0.5
        ):
            flags.append("lifetime_mostly_censored")
        names = sorted(item.group.protein_atom_names)
        item.metrics["protein_atoms"] = ";".join(names)
        # **リガンド側の原子名。** 低分子モードの `ligand_atom_names`。
        # どの原子がそのファーマコフォアを作っているかは設計でそのまま使う
        # （「この窒素を外せるか」の答えが変わる）。タンパク質側は出していたのに
        # リガンド側は列だけあって空のままだった。
        item.metrics["ligand_atom_names"] = ";".join(sorted(item.group.ligand_atom_names))
        # **主鎖が媒介しているか。** 主鎖の H 結合は側鎖を変えても消えないので、
        # 「この相互作用を外せるか」という設計上の問いの答えが変わる。
        item.metrics["backbone_mediated"] = bool(names) and all(
            name.upper() in BACKBONE_ATOM_NAMES for name in names
        )
        ligand_residue = residue_key(
            str(item.group.extra.get("ligand_chain") or ""),
            int(item.group.extra.get("ligand_resseq") or 0),
            str(item.group.extra.get("ligand_icode") or ""),
        )
        # **末端残基は偽の一過性相互作用を生む**（ペプチド末端がほつれる。計画 §5）。
        item.metrics["terminal_residue"] = residue in terminals or ligand_residue in terminals
        # **プロトン化は結果ではなく仮定である**（計画 §6）。His やタウトマーの
        # 誤りは Donor ↔ Acceptor を反転させるので、近くに滴定可能な残基が
        # あることは読者に伝える。直せはしないが、見えるようにはできる。
        item.metrics["ambiguous_protonation_nearby"] = (
            residue in titratable or ligand_residue in titratable
        )
        # **リガンド側残基の形。** 二次構造は最頻値、埋没度は run 間の平均。
        shape = _residue_shape_of(
            diagnostics,
            str(item.group.extra.get("ligand_chain") or ""),
            int(item.group.extra.get("ligand_resseq") or 0),
            str(item.group.extra.get("ligand_icode") or ""),
        )
        item.metrics["secondary_structure"] = shape.get("secondary_structure", "")
        item.metrics["ligand_res_rel_burial"] = shape.get("rel_burial", "")
        # **フィーチャの局所環境。** どの原子かは `ligand_atom_names` が伝えるが、
        # その原子が何に付いているかは別の情報である（芳香環上の窒素と脂肪鎖上の
        # 窒素では、置き換えの自由度がまったく違う）。
        item.metrics["ligand_feature_env_smiles"] = str(
            item.group.extra.get("ligand_feature_env_smiles") or ""
        )
        # **ポケットの状態。** 二峰性なら単一の平均点を出すのは誤りなので、
        # 状態の数を出す（計画 §2）。run をまたいだ最大を取る。
        states = [
            int(record["pocket_states"]["n_states"])
            for record in diagnostics.values()
            if isinstance(record, dict) and "pocket_states" in record
        ]
        if states:
            item.metrics["n_pocket_states_observed"] = max(states)
            item.metrics["pocket_state_id"] = "mixed" if max(states) > 1 else "single"
        if item.metrics["terminal_residue"]:
            flags.append("terminal_residue")
        # **人工の末端は本物の末端と区別する。** 未観測の領域で鎖が切れていると、
        # 調製はそこで鎖を分けて荷電末端かキャップを付ける。どちらも入力の構造が
        # 語っていないものなので、その残基の接触を実測と同じ重みで読んではいけない
        # （実測で GPCR の切断端はリガンドから 4–7 Å に来る）。
        if residue in break_termini or ligand_residue in break_termini:
            flags.append("chain_break_terminus")
        if item.metrics["ambiguous_protonation_nearby"]:
            flags.append("ambiguous_protonation")
        item.metrics["flags"] = ";".join(flags)


#: 主鎖の原子名。`backbone_mediated` の判定に使う。


def _residue_shape_of(
    diagnostics: dict[str, Any], chain: str, resseq: int, icode: str = ""
) -> dict[str, Any]:
    """リガンド側残基の二次構造と埋没度を run 間でまとめる。

    二次構造は**最頻値**（記号なので平均できない）、埋没度は run 等重みの平均。
    """
    key = residue_key(str(chain).upper(), resseq, icode)
    records = [
        record["residue_shape"][key]
        for record in diagnostics.values()
        if isinstance(record, dict) and key in (record.get("residue_shape") or {})
    ]
    if not records:
        return {}
    out: dict[str, Any] = {}
    codes = [str(item["secondary_structure"]) for item in records if "secondary_structure" in item]
    if codes:
        out["secondary_structure"] = max(set(codes), key=codes.count)
    burials = [float(item["rel_burial"]) for item in records if "rel_burial" in item]
    if burials:
        out["rel_burial"] = round(sum(burials) / len(burials), 4)
    return out


def _sidechain_rmsf_of(
    diagnostics: dict[str, Any], chain: str, resseq: int, icode: str = ""
) -> float | str:
    """その残基の側鎖 RMSF を run 間で平均する。無ければ空文字。

    **run 等重みで平均する**（フレーム数の多い run に引きずられない）。
    値が無いのは、側鎖を持たない残基（グリシン）か、その残基が部分集合
    トポロジに入っていない場合。**0 で埋めない** — 「揺らいでいない」と
    「測っていない」は別である。
    """
    key = residue_key(chain, resseq, icode)
    values = [
        float(record["sidechain_rmsf"][key])
        for record in diagnostics.values()
        if isinstance(record, dict) and key in (record.get("sidechain_rmsf") or {})
    ]
    if not values:
        return ""
    return round(sum(values) / len(values), 4)


#: 末端の候補から外す残基（水とイオン）。ポリマーの一部ではない。
SOLVENT_RESNAMES = frozenset({"HOH", "WAT", "TIP3", "DOD", "NA", "CL", "K", "MG", "ZN", "CA"})

#: プロトン化状態が pH と環境で変わり得る残基。**仮定であることを印にする。**
TITRATABLE_RESNAMES = frozenset({"HIS", "HID", "HIE", "HIP", "ASP", "GLU", "CYS", "LYS", "TYR"})


def _residue_context(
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
        key = _residue_key_in_residue(next(iter(residue.atoms)), identity_of, chain_of)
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
    terminals = _input_chain_terminals(run)
    return terminals, titratable


def _chain_break_termini(run: Any, chain_break_a: float | None) -> set[str]:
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


def _input_chain_terminals(run: Any) -> set[str]:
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


def _runs_with_trusted_map(runs: list[Any]) -> list[Any]:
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


def _residue_key_in_residue(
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


#: ポーズの挙動として出す列。どれも**大きいほど動いた**ので最悪値は max。
POSE_BEHAVIOUR_COLUMNS = (
    "ligand_rmsd_from_start_a",
    "ligand_rmsd_second_half_a",
    "box_excursion_a",
    "zero_contact_fraction",
)


def _pose_behaviour(group: Any, diagnostics: dict[str, Any]) -> dict[str, Any]:
    """その行に寄与した run のポーズ挙動（最悪値）と、閾値超過の有無。

    **棄却はしない**（計画 §5）。測った値を列に出すだけで、行は消さない。
    寄与した run が分からない（記録が無い）列は空のままにする — 0 を入れると
    「動いていない」と読まれる。
    """
    contributing = [str(key) for key in getattr(group, "series_by_run", {}) or {}]
    found: dict[str, Any] = {}
    drifted = False
    for run_id in contributing:
        qc = (diagnostics.get(run_id) or {}).get("qc") or {}
        measured = qc.get("measured") or {}
        if qc.get("exceeded"):
            drifted = True
        for column in POSE_BEHAVIOUR_COLUMNS:
            value = measured.get(column)
            if value is None:
                continue
            current = found.get(column)
            found[column] = float(value) if current is None else max(current, float(value))
    if drifted:
        # `annotate` が `flags` に写してから捨てる（出力列ではない）。
        found["_pose_drifted"] = True
    return found


def _prep_identities_of(run: Any) -> dict[int, tuple[str, int, str, str, str]]:
    """その run の調製時の残基 ID（`subset_atoms.json` の `prep_residues`）。

    **判定対象のレプリカ自身の記録を読む。** 番号は部分集合（XTC）内の原子
    番号なので、別の run の記録を当てると別の原子を指す。
    """
    from ..frame.subset import prep_identities

    topology = getattr(run, "topology", None)
    if not topology:
        return {}
    return prep_identities(Path(str(topology)).parent)


def _rebuilt_atom_key(
    atom: Any,
    recorded: dict[int, tuple[str, int, str, str, str]],
    identity_of: dict[int, tuple[str, int, str, str, str]] | None,
    chain_of: Callable[[Any], str],
) -> str | None:
    """補われた原子が属する入力残基の鍵。決められなければ `None`。

    **補われた原子自身のローカル番号で調製記録を引く。**

    レビュー指摘 [P2]: 残基内の「最初に対応が付いた原子」から引いていたので、
    部分集合 PDB で挿入コードが落ちて統合された 106 / 106A では常に 106 が
    選ばれた。実測 — 補ったのは `R:CYS106A` の SG 1 個だけ（記録にもそう
    入っている）なのに、CSV は **CYS106=True・CYS106A=False** と逆に出た。
    """
    index = int(getattr(atom, "index", -1))
    found = recorded.get(index)
    if found is not None:
        return residue_key(found[0], found[1], found[2])
    # **記録が無い旧形式では、残基内の候補が一意のときだけ確定できる。**
    # 複数の入力残基を指す原子が同じ残基にあるなら、どちらに補ったのかは
    # 決まらない（印を付けない）。
    if identity_of:
        candidates = {
            (value[0], value[1], value[2])
            for sibling in getattr(getattr(atom, "residue", None), "atoms", ()) or ()
            if (value := identity_of.get(int(getattr(sibling, "index", -1)))) is not None
        }
        if len(candidates) == 1:
            chain, resseq, icode = next(iter(candidates))
            return residue_key(chain, resseq, icode)
        if candidates:
            return None
    return residue_key(chain_of(atom), int(getattr(atom, "resid", 0)))


def _rebuilt_residues(
    run: Any,
    chain_of: Callable[[Any], str],
    element_of: Callable[[Any], str],
    identity_of: dict[int, tuple[str, int, str, str, str]] | None = None,
) -> set[str]:
    """入力 PDB に無い重原子を含む残基。**観測値のように見せない**ための印。

    PDBFixer が補った原子（欠けた側鎖やループ）がここに入る。原子対応が無い
    ところは入力の構造が語っていない場所なので、その残基に紐づく座標は
    「測った」とは言えない。
    """
    frame = run.input_frame
    if frame is None:
        return set()
    try:
        import MDAnalysis as mda

        universe = mda.Universe(str(run.topology))
    except Exception:  # pragma: no cover - トポロジが読めないなら印は付けない
        return set()
    # **同定もこの run 自身の対応で引く。** 渡された表は先頭レプリカの
    # ローカル番号で引かれているので、別のレプリカでは別の原子を指す。
    own = identity_of
    if getattr(frame, "atom_map", None):
        from ..frame.inputframe import identities_by_topology_atom

        try:
            own = identities_by_topology_atom(frame) or identity_of
        except (OSError, ValueError):
            own = identity_of
    recorded = _prep_identities_of(run)
    rebuilt: set[str] = set()
    for atom in universe.atoms:
        if element_of(atom).upper() == "H":
            continue
        if int(atom.index) in frame.atom_map:
            continue
        key = _rebuilt_atom_key(atom, recorded, own, chain_of)
        if key is not None:
            rebuilt.add(key)
    return rebuilt


__all__ = [
    "BACKBONE_ATOM_NAMES",
    "TITRATABLE_RESNAMES",
    "annotate",
    "summarise_directions",
]
