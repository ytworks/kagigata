"""周期境界の後始末。**これが無いと界面のある系が「相互作用 0」になる。**

実測で踏んだ（グリコフォリン A の膜貫通二量体、鎖 A と B は共有結合で繋がって
いない）:

    トポロジ（第 1 フレーム）  A-B 最接近 2.18 Å、4.5 Å 以内に 993 ペア
    軌道のフレーム             A-B 最接近 61.05 Å、4.5 Å 以内に 0 ペア
    系の広がり 76×78×120 Å が箱 60×63×88 Å を超えていた

ProLIF は箱を知らないので、相互作用を 1 つも見つけなかった。界面のある系が
「何も無い」と報告された。

**インスリンで露見しなかった理由。** あちらは A 鎖と B 鎖がジスルフィドで繋がった
1 分子なので、畳まれるときも一緒に動いた。つまり「たまたま通っていた」のであって、
正しかったわけではない。共有結合で繋がっていない PPI では必ず踏む。

ここは合成データで厳密に検査できる（真値を自分で置けるので）。GPU も MD も要らない。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from kagigata.frame.pbc import fix_frame, image_near, make_whole, molecule_indices

#: 立方体の箱（nm）。
BOX = np.diag([6.0, 6.0, 6.0])


def test_molecules_are_found_from_bonds() -> None:
    """結合でつながった原子のまとまりを取れること。"""
    openmm_app = pytest.importorskip("openmm.app")

    topology = openmm_app.Topology()
    chain = topology.addChain("A")
    carbon = openmm_app.Element.getBySymbol("C")

    # 3 原子が繋がった分子と、2 原子が繋がった分子と、孤立した 1 原子。
    first = topology.addResidue("AAA", chain)
    atoms = [topology.addAtom("C", carbon, first) for _ in range(3)]
    topology.addBond(atoms[0], atoms[1])
    topology.addBond(atoms[1], atoms[2])

    second = topology.addResidue("BBB", chain)
    pair = [topology.addAtom("C", carbon, second) for _ in range(2)]
    topology.addBond(pair[0], pair[1])

    third = topology.addResidue("CCC", chain)
    topology.addAtom("C", carbon, third)

    molecules = molecule_indices(topology)
    sizes = sorted(len(group) for group in molecules)
    assert sizes == [1, 2, 3], f"分子の分かれ方が違う: {sizes}"


def test_a_molecule_split_across_the_box_is_made_whole() -> None:
    """箱の面で切れた分子を連結すること。

    2 原子を 0.2 nm 離して置き、片方だけ箱 1 つぶん動かす。連結すれば元の
    0.2 nm に戻るはず。
    """
    positions = np.array([[0.1, 3.0, 3.0], [5.9, 3.0, 3.0]])
    molecules = [np.array([0, 1])]
    whole = make_whole(positions, BOX, molecules)
    distance = float(np.linalg.norm(whole[0] - whole[1]))
    assert distance == pytest.approx(0.2), f"連結後の距離が {distance:.3f} nm"


def test_make_whole_follows_a_long_chain() -> None:
    """**基準を累積的に更新すること。**

    直鎖状に長い分子（脂質など）では、最初の原子からの距離が半箱を超える。
    最初の原子だけを基準にすると、遠い端が折り返されてしまう。
    """
    # 0.2 nm 刻みで 40 原子＝ 7.8 nm の鎖。箱（6 nm）より長い。
    positions = np.array([[0.2 * i, 3.0, 3.0] for i in range(40)])
    # 箱に畳む（本来 OpenMM がやること）。
    wrapped = positions % 6.0
    whole = make_whole(wrapped, BOX, [np.arange(40)])
    steps = np.linalg.norm(np.diff(whole, axis=0), axis=1)
    assert np.allclose(steps, 0.2, atol=1e-6), (
        f"連結後の結合長が揃っていない（最大 {steps.max():.3f} nm）。"
        "基準を更新せずに最初の原子だけを見ていないか"
    )


def test_the_ligand_is_imaged_next_to_the_receptor() -> None:
    """**これが本体。** 別のイメージに置かれたリガンドを受容体の隣へ戻す。"""
    receptor = np.array([[1.0, 1.0, 1.0], [1.2, 1.0, 1.0]])
    # 受容体の 0.3 nm 隣にあるべきリガンドが、箱 1 つぶん離れて置かれている。
    ligand = np.array([[1.5 + 6.0, 1.0, 1.0], [1.7 + 6.0, 1.0, 1.0]])
    positions = np.vstack([receptor, ligand])

    before = np.linalg.norm(positions[2:][:, None, :] - positions[:2][None, :, :], axis=-1).min()
    assert before > 5.0, "この検査の前提（離れている）が崩れている"

    fixed = image_near(positions, BOX, np.array([2, 3]), receptor.mean(axis=0))
    after = np.linalg.norm(fixed[2:][:, None, :] - fixed[:2][None, :, :], axis=-1).min()
    assert after == pytest.approx(0.3, abs=1e-6), f"戻した後の距離が {after:.3f} nm"


def test_a_multi_chain_ligand_keeps_its_internal_geometry() -> None:
    """**リガンドが複数の鎖でも、鎖の間の相対位置を壊さないこと。**

    分子ごとに動かすと、PPI のリガンド（複数鎖）がばらける。渡された原子群を
    まとめて 1 つの剛体として動かす。
    """
    receptor = np.array([[1.0, 1.0, 1.0]])
    # 2 本の鎖からなるリガンド。鎖の間は 0.5 nm。
    ligand = np.array([[1.5 + 6.0, 1.0, 1.0], [2.0 + 6.0, 1.0, 1.0]])
    positions = np.vstack([receptor, ligand])
    inside = np.linalg.norm(ligand[0] - ligand[1])

    fixed = image_near(positions, BOX, np.array([1, 2]), receptor.mean(axis=0))
    assert float(np.linalg.norm(fixed[1] - fixed[2])) == pytest.approx(inside)


def test_fix_frame_recovers_a_split_interface() -> None:
    """**実測した症状を合成で再現し、直ることを確かめる。**

    繋がっていない 2 本の鎖が別のイメージに畳まれた状態から、接触が戻ること。
    """
    # 鎖 A（3 原子、x = 2.0/2.2/2.4）と鎖 B（同じ形を x に 0.25 ずらしたもの、
    # x = 2.25/2.45/2.65）。**最近接の原子対は 2.4 と 2.45 なので 0.05 nm** で、
    # 鎖全体のずれ（0.25 nm）とは別の量である。
    chain_a = np.array([[2.0, 3.0, 3.0], [2.2, 3.0, 3.0], [2.4, 3.0, 3.0]])
    chain_b = chain_a + np.array([0.25, 0.0, 0.0])
    expected_closest = 0.05
    # B だけを箱 1 つぶんずらす（OpenMM が別のイメージに畳んだ状態）。
    positions = np.vstack([chain_a, chain_b + np.array([6.0, 0.0, 0.0])])
    molecules = [np.array([0, 1, 2]), np.array([3, 4, 5])]

    broken = np.linalg.norm(positions[3:][:, None, :] - positions[:3][None, :, :], axis=-1).min()
    assert broken > 5.0, f"壊れた状態の最接近が {broken:.2f} nm（前提が崩れている）"

    fixed = fix_frame(positions, BOX, molecules, np.array([3, 4, 5]), np.array([0, 1, 2]))
    recovered = np.linalg.norm(fixed[3:][:, None, :] - fixed[:3][None, :, :], axis=-1).min()
    assert recovered == pytest.approx(expected_closest, abs=1e-6), (
        f"直した後の最接近が {recovered:.3f} nm（{expected_closest} nm が期待）"
    )


def test_fix_frame_is_a_no_op_when_nothing_is_split() -> None:
    """既に正しく置かれているフレームを動かさないこと（偽の修正をしない）。"""
    chain_a = np.array([[3.0, 3.0, 3.0], [3.2, 3.0, 3.0]])
    chain_b = np.array([[3.45, 3.0, 3.0], [3.65, 3.0, 3.0]])
    positions = np.vstack([chain_a, chain_b])
    fixed = fix_frame(
        positions, BOX, [np.array([0, 1]), np.array([2, 3])], np.array([2, 3]), np.array([0, 1])
    )
    np.testing.assert_allclose(fixed, positions, atol=1e-9)


def test_fix_frame_without_a_ligand_only_makes_molecules_whole() -> None:
    """リガンドが無いときは連結だけすること（基準が無いので移せない）。"""
    positions = np.array([[0.1, 3.0, 3.0], [5.9, 3.0, 3.0]])
    fixed = fix_frame(positions, BOX, [np.array([0, 1])], np.array([], dtype=int), np.array([0, 1]))
    assert float(np.linalg.norm(fixed[0] - fixed[1])) == pytest.approx(0.2)


def test_box_matrix_reads_openmm_vectors() -> None:
    """OpenMM の箱ベクトルを行列にできること。"""
    openmm = pytest.importorskip("openmm")
    from openmm import unit

    from kagigata.frame.pbc import box_matrix

    vectors = (
        openmm.Vec3(6.0, 0, 0) * unit.nanometer,
        openmm.Vec3(0, 6.5, 0) * unit.nanometer,
        openmm.Vec3(0, 0, 8.0) * unit.nanometer,
    )
    matrix = box_matrix(unit.Quantity(list(vectors)))
    np.testing.assert_allclose(np.diag(matrix), [6.0, 6.5, 8.0])


def test_each_ligand_chain_is_imaged_independently() -> None:
    """**退行テスト。独立した 2 本の鎖のうち片方しか戻らなかった。**

    レビュー指摘 [P1]: リガンド側をまとめて 1 つの剛体として動かしていたので、
    2 本の鎖が別々の周期像にあると片方だけが受容体の隣に来た。レビューの実測
    では A–C の最接近が **3.06 Å から 66.50 Å** になり、物理的には同じ配座
    なのに下流が読む界面が 1 つ消えた（こちらの対照では 2.68 → 104.67 Å）。

    各鎖を独立に箱ベクトル分動かしても、**書き出す接触距離が不変**であること。
    """
    box = np.diag([120.0, 120.0, 120.0])
    receptor_atoms = np.random.default_rng(0).normal(scale=2.0, size=(10, 3))
    first = receptor_atoms[:5] + np.array([8.0, 0.0, 0.0])
    second = receptor_atoms[:5] - np.array([8.0, 0.0, 0.0])
    positions = np.vstack([receptor_atoms, first, second])
    receptor = np.arange(10)
    ligand = np.arange(10, 20)
    molecules = [np.arange(10), np.arange(10, 15), np.arange(15, 20)]

    def contacts(coordinates: np.ndarray) -> tuple[float, float]:
        fixed = fix_frame(coordinates, box, molecules, ligand, receptor)

        def closest(left: np.ndarray, right: np.ndarray) -> float:
            return float(
                np.min(np.linalg.norm(fixed[left][:, None, :] - fixed[right][None, :, :], axis=-1))
            )

        return closest(receptor, np.arange(10, 15)), closest(receptor, np.arange(15, 20))

    expected = contacts(positions)
    assert expected[0] < 5.0 and expected[1] < 5.0, "この検査の前提（どちらも接触）が崩れている"

    # 鎖ごとに、箱ベクトルの各方向へ 1 箱分動かしても同じ接触距離になること。
    for members in (slice(10, 15), slice(15, 20)):
        for axis in range(3):
            moved = positions.copy()
            moved[members] += box[axis]
            got = contacts(moved)
            assert got == pytest.approx(expected, abs=1e-6), (
                f"鎖 {members} を軸 {axis} に 1 箱分動かすと接触距離が変わる: {got}"
            )


def test_both_sides_are_imaged_whatever_the_roles_are() -> None:
    """**退行テスト。受容体が独立 2 鎖だと、同じ配置から違う界面が出た。**

    レビュー指摘 [P1]（9 巡目）: リガンド側だけを成分ごとに置いていたので、
    3 鎖 A/B/C で A を受容体にすると C の像を変えても A–C は保たれるのに、
    **B/C を受容体・A をリガンド**にすると A–C が 2.68 → 104.67 Å になった
    （レビューでは A–B が 3.05 → 81.90 Å）。受容体の成分が別々の像にあると、
    リガンドはそのうち片方の界面にしか合わせられない。

    **鎖の役割と周期像を独立に変えた対照**で、接触距離が不変であること。
    """
    box = np.diag([120.0, 120.0, 120.0])
    first = np.random.default_rng(0).normal(scale=2.0, size=(10, 3))
    second = first[:5] + np.array([8.0, 0.0, 0.0])
    third = first[:5] - np.array([8.0, 0.0, 0.0])
    positions = np.vstack([first, second, third])
    molecules = [np.arange(10), np.arange(10, 15), np.arange(15, 20)]
    chain_a, chain_b, chain_c = np.arange(10), np.arange(10, 15), np.arange(15, 20)

    def contacts(coordinates: np.ndarray, ligand: np.ndarray, receptor: np.ndarray):
        fixed = fix_frame(coordinates, box, molecules, ligand, receptor)

        def closest(left: np.ndarray, right: np.ndarray) -> float:
            return float(
                np.min(np.linalg.norm(fixed[left][:, None, :] - fixed[right][None, :, :], axis=-1))
            )

        return closest(chain_a, chain_b), closest(chain_a, chain_c)

    roles = [
        ("A が受容体", np.concatenate([chain_b, chain_c]), chain_a),
        ("B/C が受容体", chain_a, np.concatenate([chain_b, chain_c])),
    ]
    for label, ligand, receptor in roles:
        expected = contacts(positions, ligand, receptor)
        assert max(expected) < 5.0, f"{label}: この検査の前提（どちらも接触）が崩れている"
        for members in (slice(10, 15), slice(15, 20), slice(0, 10)):
            for axis in range(3):
                moved = positions.copy()
                moved[members] += box[axis]
                got = contacts(moved, ligand, receptor)
                assert got == pytest.approx(expected, abs=1e-6), (
                    f"{label}: 鎖 {members} を軸 {axis} に動かすと接触が変わる: {got}"
                )


def test_the_minimum_image_distance_ignores_which_image_an_atom_sits_in() -> None:
    """未保存相手の距離は**最小像距離**で測ること。

    レビュー指摘 [P1]: 素の距離で数えていたので、同じ物理配置でも保存範囲外の
    鎖が別の周期像にあると警告が消えた（通常像で 1 フレーム・9 原子 →
    箱 1 個分動かすと 0 フレーム・0 原子）。
    """
    from kagigata.frame.pbc import minimum_image_distances

    box = np.diag([12.0, 12.0, 12.0])
    ligand = np.array([[0.0, 0.0, 0.0]])
    partner = np.array([[0.3, 0.0, 0.0]])
    assert minimum_image_distances(partner, ligand, box)[0] == pytest.approx(0.3)
    # 箱 1 個分ずらしても同じ距離になること。
    for axis in range(3):
        moved = partner + box[axis]
        assert minimum_image_distances(moved, ligand, box)[0] == pytest.approx(0.3)


def test_unwrapping_follows_bonds_not_atom_order() -> None:
    """**退行テスト。原子行の順で共有結合が箱をまたいだまま出力された。**

    レビュー指摘 [P1]（11 巡目）: `make_whole` は原子の並び順に「直前の原子」を
    基準にしていたので、結合していない原子（25.79 Å 離れている）を基準に
    展開した。同梱のインスリン 4INS の A/B 鎖で原子行の並びだけを変えると、
    A7–B7 の S–S が **1.966 → 46.588 Å**、鎖間 4.5 Å 以内の重原子対が
    254 組から 0 組になった（こちらの実測では 2.001 → 47.477 Å）。

    結合グラフを渡して幅優先で展開すれば、並びに依らない。
    """
    from openmm import app, unit

    from kagigata.frame.pbc import bond_graph, make_whole, molecule_indices

    edge = 4.7675  # nm（レビューと同じ 47.675 Å の箱）
    box = np.diag([edge, edge, edge])
    data = Path(__file__).resolve().parents[1] / "data" / "complex_touching.pdb"
    pdb = app.PDBFile(str(data))
    modeller = app.Modeller(pdb.topology, pdb.positions)
    modeller.addHydrogens(app.ForceField("amber14-all.xml", "amber14/tip3p.xml"))
    topology = modeller.topology
    positions = np.array(modeller.positions.value_in_unit(unit.nanometer))
    # 箱の境界をまたぐように置き、OpenMM と同じく畳む。
    positions = positions - positions.mean(axis=0)
    wrapped = positions - np.floor(positions @ np.linalg.inv(box)) @ box

    sulfurs = [
        (atom.residue.chain.id, int(atom.residue.id), int(atom.index))
        for atom in topology.atoms()
        if atom.name == "SG"
    ]
    heavy = {
        chain: [
            int(atom.index)
            for atom in topology.atoms()
            if atom.residue.chain.id == chain and atom.element.symbol != "H"
        ]
        for chain in ("A", "B")
    }

    def measure(whole: np.ndarray) -> tuple[list[float], int]:
        gaps = sorted(
            float(np.linalg.norm(whole[left] - whole[right])) * 10.0
            for index, (chain_l, _resl, left) in enumerate(sulfurs)
            for chain_r, _resr, right in sulfurs[index + 1 :]
            if chain_l != chain_r
        )
        distances = (
            np.linalg.norm(whole[heavy["A"]][:, None, :] - whole[heavy["B"]][None, :, :], axis=-1)
            * 10.0
        )
        return [round(gap, 3) for gap in gaps[:2]], int(np.count_nonzero(distances <= 4.5))

    adjacency = bond_graph(topology)
    components = molecule_indices(topology)
    expected = measure(make_whole(wrapped, box, components, adjacency))
    # 入力の S–S は 1.97 / 2.00 Å（4INS の鎖間ジスルフィド 2 本）。
    assert expected[0] == pytest.approx([1.966, 2.001], abs=0.01)
    assert expected[1] > 200, "この検査の前提（鎖間が接触している）が崩れている"

    generator = np.random.default_rng(0)
    for seed in range(5):
        shuffled = []
        for members in components:
            members = members.copy()
            generator.shuffle(members)
            shuffled.append(members)
        got = measure(make_whole(wrapped, box, shuffled, adjacency))
        assert got == expected, f"原子順 {seed} で結合長か接触が変わる: {got}"


def test_the_reporter_only_unwraps_the_molecules_it_writes() -> None:
    """書き出す分子だけを連結し直す。**書き出す座標は変わらない。**

    全分子を毎フレーム辿ると、膜系では水 7 万分子の幅優先探索が積分より
    高くつく。実測（GLP-1R、222,039 原子）: 保存を伴う本番が **25 ns/day**、
    保存の無い平衡化が **105 ns/day** で、4 分の 3 が書き出し側のコストだった
    （GPU は 0% で遊んでいた）。

    ここで守るのは「速くしたことで出力が変わっていない」こと。部分集合に
    入らない分子を触らなくても、**書き出す原子の座標は 1 ビットも変わらない**。
    """
    # 書き出す 2 分子（界面を作る）と、触る必要のない「水」を 50 個。
    positions = [
        [1.0, 1.0, 1.0],
        [1.2, 1.0, 1.0],  # 分子 0（受容体）
        [5.9, 1.0, 1.0],
        [0.1, 1.0, 1.0],  # 分子 1（リガンド。箱をまたいでいる）
    ]
    bonds = [(0, 1), (2, 3)]
    for water in range(50):
        base = len(positions)
        # 箱をまたいだ水。連結すれば動くが、書き出さないので誰も読まない。
        positions += [[5.95, 0.1 * water, 2.0], [0.05, 0.1 * water, 2.0]]
        bonds.append((base, base + 1))
    coords = np.array(positions, dtype=float)

    subset = np.array([0, 1, 2, 3], dtype=int)
    ligand = np.array([2, 3], dtype=int)
    receptor = np.array([0, 1], dtype=int)
    molecules = [np.array(pair, dtype=int) for pair in bonds]
    adjacency: dict[int, list[int]] = {}
    for left, right in bonds:
        adjacency.setdefault(left, []).append(right)
        adjacency.setdefault(right, []).append(left)

    needed = set(subset.tolist()) | set(ligand.tolist())
    only_written = [m for m in molecules if any(int(i) in needed for i in m)]
    assert len(only_written) == 2, "絞り込めていない"

    everything = fix_frame(coords, BOX, molecules, ligand, receptor, adjacency)
    filtered = fix_frame(coords, BOX, only_written, ligand, receptor, adjacency)
    assert np.array_equal(everything[subset], filtered[subset]), "絞り込みで書き出す座標が変わった"
    # 触らなかった分子は（当然）元のまま。
    assert not np.array_equal(everything[4:], filtered[4:])


def test_the_kd_tree_gives_the_same_closest_approach_as_the_full_pair_loop() -> None:
    """**KD 木に替えても答えが変わらないこと。**

    `_closest_approach` は像選び（Prim の順序）の中で何百回も呼ばれるので、
    素朴な全対（`(n_left, n_right, 3)` の一時配列）ではタンパク質を全部保存した
    系で **1 フレーム 29.5 秒**かかった（実測、222k 原子の膜系。その間 GPU は
    0% で、本番が積分ではなく像選びで律速していた）。KD 木で 32 倍速くなり、
    実際のフレームで座標は完全一致した（最大差 0.0）。

    ここで守るのは速さではなく**同じ答えであること**。距離が変われば選ぶ像が
    変わり、界面が壊れる。
    """
    from kagigata.frame.pbc import _closest_approach

    generator = np.random.default_rng(20261201)
    for _trial in range(5):
        left = generator.uniform(-3.0, 3.0, size=(40, 3))
        right = generator.uniform(-3.0, 3.0, size=(55, 3))
        expected = float(np.min(np.linalg.norm(left[:, None, :] - right[None, :, :], axis=-1)))
        assert _closest_approach(right)(left) == pytest.approx(expected, abs=1e-12)

    # 空の側は無限（置く相手がいない）。
    empty = np.zeros((0, 3))
    assert _closest_approach(empty)(np.zeros((3, 3))) == float("inf")
    assert _closest_approach(np.zeros((3, 3)))(empty) == float("inf")
