"""fdef の定義から**点の座標**を出す。kagiana と座標を一致させる要所。

kagiana（鍵穴）は同じ `BaseFeatures.fdef` から候補分子のフィーチャを置き、
**点の距離**で照合する。だからこちらが出す点は、あちらが同じ分子で得る点と
同じ原子・同じ重み・同じ族から出ていなければ当たらない。

守っていること（どれも実測の反例がある）:

1. **重みを使う。** fdef のフィーチャは原子ごとに重みを持つ。酢酸イオンの
   `ZnBinder5` は 4 原子のうち酸素 2 つにだけ重み 0.5 を持ち、素の重心とは
   0.70 Å ずれる。重みは Python に出ていないので探りで復元する。
2. **族が実在することを確かめる。** 中性メチルアミンの N は ProLIF の
   `HBAcceptor` に一致するが、fdef に `Acceptor` は 0 件。座標の取り方が
   一致していても、族が無い化学には当たらない。
3. **疎水は `LumpedHydrophobe` を使う。** fdef は `Hydrophobe` を原子 1 個、
   環や脂肪鎖の全体を lumped として定義する。前者では点が環の縁を回る。

`analysis/grouping.py` から切り出してある（1 モジュール 600 行の上限）。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..pharm.mapping import PointRule
from ..pharm.points import point_from_atoms
from .fingerprint import Observation

#: fdef のフィーチャ 1 つ: (原子, 正規化した重み)。
FdefFeature = tuple[tuple[int, ...], tuple[float, ...]]

#: 1 つの原子・1 つの族に当たるフィーチャ**全部**（原子数の多い順）。
#:
#: 1 候補に絞ったものを渡していたとき、トリフェニレンの中央環が原子順しだいで
#: 落ちた（`pharm/features.py` の反例）。選ぶのはここの仕事である。
FdefCandidates = tuple[FdefFeature, ...]


def _fdef_features_by_atom(ligand_template: Any) -> dict[int, dict[str, FdefCandidates]]:
    """リガンドの原子番号（部分集合トポロジ）→ {feature family: ((原子, 重み), …)}。

    **点の座標を kagiana と一致させるためのもの。** レビュー指摘 [P1]:
    `PointRule.FEATURE_CENTROID` は「その原子が属する RDKit フィーチャ全体の
    重心」と定義されているのに、渡していたのは **ProLIF が報告した接触原子
    そのまま**だった。つまり規則が何もしておらず、参加原子の重心（=
    `GROUP_CENTROID`）と同じだった。多原子の荷電基でも、ProLIF が返した
    1 原子が点になっていた。

    害は 2 つ。

    1. **点が飛ぶ。** フェニル環の疎水接触ではフレームごとに近づいた炭素が
       違う（ProLIF は接触した 1〜2 原子を返す）。接触原子の重心は環の縁を
       回るので `r68` が広がり、出てくるのは「環がどこかにある」という弱い
       制約になる。
    2. **kagiana と座標が合わない。** あちらは fdef の定義（原子と**重み**）
       から点を置く。族名が同じでも座標が違えば、全点一致を要求するクエリは
       当たらない。

    重みを無視できないことは実測で確かめた: 酢酸イオンの `ZnBinder5` は
    4 原子のうち酸素 2 つにだけ重み 0.5 を持ち、素の重心とは **0.70 Å** ずれる。

    fdef は RDKit 同梱の `BaseFeatures.fdef`（kagiana と同じ）。
    **1 本の軌道につき 1 回だけ作る**（フィーチャ探索と重みの復元は安くない）。
    """
    molecule = getattr(ligand_template, "molecule", None)
    parents = getattr(ligand_template, "parent_indices", None)
    if molecule is None or parents is None:
        return {}
    try:
        from ..pharm.features import fdef_feature_weights

        local = fdef_feature_weights(molecule)
    except Exception:  # pragma: no cover - フィーチャが引けないことは致命ではない
        return {}
    if molecule.GetNumAtoms() != len(parents):
        return {}
    # **鎖をまたぐ結合を切られた原子を含むフィーチャは落とす。**
    #
    # 切られた側は結合相手を 1 つ失った形で残るので、配位数に依存する定義が偽に
    # 成立する。実測（インスリン A+B）— 分割前の分子で硫黄に当たるフィーチャは
    # **0 件**なのに、鎖ごとに切ると切られた 4 本の硫黄に `ZnBinder1`
    # （`[S;D1]-[#6]`）が当たり、未観測の `MetalDonor` 候補として行に出ていた。
    # 鎖内のジスルフィドは degree 2 なので正しく当たらない。**落として失うものは
    # 無い**（分割前に 1 件も無いことが、それを言っている）。
    severed = frozenset(int(index) for index in getattr(ligand_template, "severed_atoms", ()) or ())

    to_parent = [int(value) for value in parents]
    mapped: dict[int, dict[str, FdefCandidates]] = {}
    for index, by_family in local.items():
        if index >= len(to_parent):
            continue
        for family, found in by_family.items():
            # **候補は全部写す。** ここで落とすと、どれを採るかの判断が
            # 原子順に左右される（トリフェニレンの中央環）。
            kept: list[tuple[tuple[int, ...], tuple[float, ...]]] = []
            for atoms, weights in found:
                if any(atom >= len(to_parent) for atom in atoms):
                    continue
                in_parent = tuple(to_parent[atom] for atom in atoms)
                if severed.intersection(in_parent):
                    continue
                kept.append((in_parent, weights))
            usable = tuple(kept)
            if usable:
                mapped.setdefault(to_parent[index], {})[family] = usable
    return mapped


#: 幾何に使う fdef 族の優先順。出力の語彙は変えない（kagiana が読む族名のまま）。
#:
#: **`Hydrophobe` では点が飛ぶ。** RDKit の fdef は `Hydrophobe` を**原子 1 個**
#: として定義し、環や脂肪鎖の全体は `LumpedHydrophobe` に入れる（実測:
#: ベンゼンの炭素は `Hydrophobe: (0,)` と `LumpedHydrophobe: (0..5)` の両方）。
#: 点が動かないことが目的なので、あるなら lumped を使う。
GEOMETRY_FAMILIES: dict[str, tuple[str, ...]] = {
    "Hydrophobe": ("LumpedHydrophobe", "Hydrophobe"),
}


def _chosen_feature(
    observation: Observation,
    features_by_atom: dict[int, dict[str, FdefCandidates]],
    family: str,
    match_observed_set: bool = False,
) -> tuple[FdefFeature, str] | None:
    """観測に対応する fdef フィーチャ 1 つと、その族。無ければ None。

    **座標と識別子は同じ選択から出す。** レビュー指摘 [P1]: 座標は観測した環と
    完全一致するフィーチャから出すようにしたのに、PPI の識別子（残基のどの
    官能基か）は別に**原子数の最も多いフィーチャ**を採っていた。その結果
    Trp の 5 員環と 6 員環に**同じ特徴 ID** が付き、

    - 別々の Phe に同時接触すると、CSV の中心は正しい 2 点なのに
      `report --query` は**1 点しか出さない**（同じ特徴は 1 点に畳むため）、
    - 同じ Phe に交互接触すると、1 群 100 フレームに潰れて**占有率が各 0.5
      ではなく両方 1.0** になり、点は**どちらの環にも無い位置**に出た
      （実測: 各中心から 1.062 Å。2 つの環中心の中点）。

    ## 規則は 1 つ: **決まるときだけ返す**

    族の優先順で、候補がある最初の族を見る。その族の候補（観測原子から集めて
    `(原子集合, 重み)` で重複を除いたもの）から、
    `(観測原子を含む数, 原子数)` の辞書式最大を採る。環
    （`match_observed_set=True`）では**完全一致**のみを候補にする。
    **最大が 2 つ以上あるなら None を返す。**

    ### 「最大の 1 つを採る」では駄目だった（原子順が結果に漏れる）

    16 分子の全接触部位を 12 通りの原子記載順で測ると、**72 部位**で点が動いた。
    最悪はデカリンとナフタレンの環融合炭素への疎水接触で **2.4 Å**。融合炭素は
    `LumpedHydrophobe` の 6 員環 2 つに等しく属し、どちらも原子数 6 なので
    「最大」が決まらず、**原子順で先に当たった環の中心**が出ていた。

    ### 正規順位や幾何では解けない

    2 つの環は**グラフ自己同型で等価**なので `CanonicalRankAtoms` の順位は
    縮退し、「観測原子の重心に近い候補」という幾何の規則も縮退する。幾何で
    裏返すと原子順ではなく**フレームごとに**点が 2.4 Å 跳ぶので、むしろ悪い。

    だから「決まらない」を結論にする。観測は「この炭素が疎水接触した」しか
    言っておらず、**どちらの環がファーマコフォアかを決めていない**。片方を
    選べば、同じだけ支持される点から 2.4 Å 離れた必須条件を主張することになる。
    接触は実在するので記録は残り（呼び出し側が接触原子の重心に落とす）、
    族名を返さないことで `point_from_fdef` が偽になり**検索用の必須点から
    外れる**。識別子側は観測原子名に落ちるので、こちらも原子順に依らない。
    """
    found = _chosen_features(observation, features_by_atom, family, match_observed_set)
    # **1 つに決まるときだけ返す。** 複数に分かれる観測（二座配位）は
    # `_chosen_features` で扱う。ここで片方を選んではいけない。
    return found[0] if len(found) == 1 else None


def _chosen_features(
    observation: Observation,
    features_by_atom: dict[int, dict[str, FdefCandidates]],
    family: str,
    match_observed_set: bool = False,
) -> tuple[tuple[FdefFeature, str], ...]:
    """観測に対応する fdef フィーチャ**すべて**と、その族。無ければ空。

    `_chosen_feature` との違いは、**1 つの観測が同時に複数のフィーチャを決める
    ことがある**点を扱うこと。カルボキシラートの二座配位がそれで、ProLIF は
    2 つの酸素を 1 つの観測で返す。

    ## なぜ「決まらない」で済ませてはいけなかったか（実測）

    同点が 2 件のとき `_chosen_feature` は None を返し、呼び出し側は
    **接触原子の重心**に落ちていた。中性酢酸（`CC(=O)O`、O–O 間 2.297 Å）で
    両方の酸素に H 結合を受ける軌道 100 フレームを流すと、出力は

        Acceptor 1 行・占有率 1.0・`localized=true`・サブサイト 0/1
        中心は**各酸素から 1.1485 Å** = 2 つの酸素の中点

    になった。**そこには一度も原子が無い。** `stats/cluster.py` の冒頭が
    「多峰の雲を平均するのが本プロダクトで単独で最も危険な失敗」と書いて
    避けようとしているものを、点を作る段で先に作っていた。

    ## 同点を 2 つに分ける条件

    候補の原子集合が**互いに素**で、かつそれぞれが観測原子を含むとき、観測は
    **どちらのフィーチャも独立に決めている**ので両方返す。サブサイトの機構が
    実在の 2 点に分ける（検証済み: 交互接触の酢酸は各酸素の上に 2 行出る）。

    集合が**重なる**ときは今までどおり何も返さない。デカリンの縮環炭素への
    疎水接触がそれで、6 員環 2 つが接触炭素を共有しており、観測は
    「この炭素が接触した」しか言っていない。どちらかを選べば、同じだけ
    支持される点から 2.4 Å 離れた必須条件を主張することになる。
    """
    wanted = GEOMETRY_FAMILIES.get(family, (family,)) if family else ()
    observed = {int(index) for index in observation.ligand_atoms}
    for name in wanted:
        pool: dict[FdefFeature, None] = {}
        for index in observation.ligand_atoms:
            for candidate in (features_by_atom.get(int(index)) or {}).get(name, ()):
                pool[candidate] = None
        if not pool:
            continue
        if match_observed_set:
            best = [candidate for candidate in pool if set(candidate[0]) == observed]
        else:
            scored = [
                ((len(observed & set(atoms)), len(atoms)), (atoms, weights))
                for atoms, weights in pool
            ]
            top = max(score for score, _ in scored)
            best = [candidate for score, candidate in scored if score == top]
        if len(best) == 1:
            return ((best[0], name),)
        if len(best) > 1 and _independently_determined(best, observed):
            return tuple((candidate, name) for candidate in best)
        return ()
    return ()


def _independently_determined(candidates: list[FdefFeature], observed: set[int]) -> bool:
    """同点の候補が、互いに素でそれぞれ観測原子を含むか。

    真なら観測は各フィーチャを独立に決めている（二座配位）。偽なら候補が
    原子を共有しており、どれがファーマコフォアかを観測は決めていない（縮環）。
    """
    seen: set[int] = set()
    for atoms, _weights in candidates:
        current = {int(index) for index in atoms}
        if not current or seen & current or not (current & observed):
            return False
        seen |= current
    return True


def _fdef_point(
    coordinates: np.ndarray,
    observation: Observation,
    features_by_atom: dict[int, dict[str, FdefCandidates]],
    family: str,
    match_observed_set: bool = False,
) -> tuple[np.ndarray, str] | None:
    """fdef のフィーチャから点を出す。合うフィーチャが無ければ None。

    族を照合するのは、1 原子が複数のフィーチャに属するため（芳香環の炭素は
    `Aromatic` と `Hydrophobe` の両方）。合わないものに広げると疎水の点が
    芳香環の重心になり、意味が変わる。

    ## どのフィーチャを採るかは、ProLIF が何を返すかで変わる

    `match_observed_set=False`（既定）: **原子数の最も多いもの**を採る。
    疎水・イオン性・アクセプタでは ProLIF が接触した 1〜2 原子を返すので、
    官能基全体に広げるのが目的である（点が飛ばない。計画 §3.2）。

    `match_observed_set=True`: **観測した原子集合と完全に一致するもの**だけを
    採る。環の積み重なりでは ProLIF が**環の全原子**を返すので、原子数で選ぶと
    縮環で誤る。実測 — インドールの 5 員環の接触（原子 3,4,5,6,7）に対し、
    6 員環（0,1,2,3,7,8）のほうが原子数が多いので選ばれ、点が**5 員環の
    中心から 2.15 Å**ずれていた（レビュー指摘 [P1]）。

    **近さ（Jaccard）で選ぶのでは足りない。** レビュー指摘 [P1]: 一致度で
    選ぶようにしたあとも、トリフェニレンの中央 6 員環への接触で**隣接環の
    中心が出て 2.410 Å ずれた**（SDF の原子記載順を変えたときだけ発現）。
    部分一致でも最良なら採ってしまうので、集合がずれた環が通る。
    **完全一致が無いなら点を出さない。** 接触そのものは実在するので記録は
    残り（呼び出し側が接触原子の重心に落とす）、族名を返さないことで
    検索用の必須点からは外れる。
    """
    found = _fdef_points(coordinates, observation, features_by_atom, family, match_observed_set)
    if len(found) != 1:
        return None
    point, chosen_family, _atoms = found[0]
    return point, chosen_family


def _fdef_points(
    coordinates: np.ndarray,
    observation: Observation,
    features_by_atom: dict[int, dict[str, FdefCandidates]],
    family: str,
    match_observed_set: bool = False,
) -> tuple[tuple[np.ndarray, str, tuple[int, ...]], ...]:
    """fdef のフィーチャから点を出す（複数のことがある）。

    返すのは `(点, 族名, その点を決めた原子集合)` の並び。原子集合を返すのは、
    **同じフレーム・同じフィーチャの点を 1 回しか数えないため**である
    （ProLIF は 1 つのフィーチャに対してタンパク質側の原子対ごとに観測を返す。
    実測 — barnase の Trp44 の疎水接触は 1 フレームに最大 12 件あり、
    すべて同じ `LumpedHydrophobe` の同じ重心を指していた）。
    """
    out: list[tuple[np.ndarray, str, tuple[int, ...]]] = []
    for (atoms, weights), chosen_family in _chosen_features(
        observation, features_by_atom, family, match_observed_set
    ):
        if not atoms or len(atoms) != len(weights):
            continue
        points = np.asarray(coordinates, dtype=float)[list(atoms)]
        out.append(
            (
                np.asarray(weights, dtype=float) @ points,
                chosen_family,
                tuple(int(index) for index in atoms),
            )
        )
    return tuple(out)


def _family_present(
    observation: Observation,
    features_by_atom: dict[int, dict[str, FdefCandidates]] | None,
    family: str,
) -> bool:
    """参加原子のどれかに、**その族の** fdef フィーチャがあるか。

    無いなら、座標の取り方が一致していても「検索に使える点」とは言えない
    （kagiana は候補分子からその族のフィーチャを探すので、無い化学には
    当たらない）。族の指定が無いときは判断できないので False に倒す。
    """
    if not features_by_atom or not family:
        return False
    wanted = GEOMETRY_FAMILIES.get(family, (family,))
    for index in observation.ligand_atoms:
        by_family = features_by_atom.get(int(index)) or {}
        if any(name in by_family for name in wanted):
            return True
    return False


def _point_for(
    rule: PointRule,
    coordinates: np.ndarray,
    observation: Observation,
    is_hydrogen: np.ndarray,
    features_by_atom: dict[int, dict[str, FdefCandidates]] | None = None,
    family: str = "",
) -> tuple[np.ndarray, str] | None:
    """1 フレームぶんの点と、**その座標を計算した fdef の族**。

    族を返すのは、対応表の族と違うことがあるため（疎水は
    `LumpedHydrophobe`）。**座標と族名が食い違うとクエリが成立しない**ので、
    出力にはこちらを載せる。`""` は対応表の族をそのまま使う意味。
    """
    # **fdef を使うのは「基そのものの点」を出す 2 つの規則だけ。**
    #
    # `HEAVY_ATOM`（水素結合）はドナー重原子そのものが点で、これは意図した
    # 定義である（計画 §3.2。H の位置ではない）。`RING_CENTROID` は ProLIF が
    # **スタックした環の原子**を返すので既に環重心であり、fdef に寄せると
    # 縮環（インドールなど）で 2 つの環が混ざって別の点になる。
    if rule in (PointRule.FEATURE_CENTROID, PointRule.GROUP_CENTROID) and features_by_atom:
        found = _fdef_point(coordinates, observation, features_by_atom, family)
        if found is not None:
            return found
        # **fdef に合う族が無い。** 接触原子の重心に落ちるが、族名を返さない
        # ことで「fdef の定義から出した点ではない」と伝える（呼び出し側が
        # 検索用の点から外す）。
    # `HEAVY_ATOM`（H 結合のドナー／アクセプタ重原子）と `RING_CENTROID`
    # （ProLIF が返すスタック環の原子）は、**座標の取り方**は fdef と一致する
    # （前者は単原子フィーチャの位置そのもの、後者は一様重みの環重心）。
    #
    # **ただし「その族が存在するか」は別の問いである。**
    #
    # レビュー指摘 [P1]: 以前は定義が一致するからと族名を無条件に返していた。
    # 実測 — 中性メチルアミン `CN` の N は ProLIF の `HBAcceptor` に一致するが、
    # **RDKit の fdef には同じ原子に `Acceptor` が 0 件**（あるのは `Donor` と
    # `PosIonizable`）。kagiana は同じ fdef で候補分子を探すので、
    # **その族が無い化学には原理的に当たらない点**を必須条件にしていた。
    # 接触は実在するので行は残し、検索用の点から外す。
    # **fdef が一致するなら、その重み付き位置をそのまま使う。**
    #
    # レビュー指摘 [P1]: `HEAVY_ATOM` は参加重原子の重心を取るが、ProLIF は
    # 角度の計測用に**隣接原子も返す**ことがある。実測 — アセトンの
    # `XBAcceptor` では (O, 隣接 C) が返るので、重心が**真の Acceptor から
    # 0.61 Å ずれた**。fdef の `Acceptor` は O 単独なので、そちらから出せば
    # ずれない（kagiana が候補分子で得る位置と一致する）。
    if rule in (PointRule.HEAVY_ATOM, PointRule.RING_CENTROID) and features_by_atom:
        # **環は観測した原子集合で照合する。** ProLIF は積み重なった環の全原子を
        # 返すので、原子数で選ぶと縮環で誤る（レビュー指摘 [P1]）。
        found = _fdef_point(
            coordinates,
            observation,
            features_by_atom,
            family,
            match_observed_set=rule is PointRule.RING_CENTROID,
        )
        if found is not None:
            return found
    fallback = _contact_centroid(coordinates, observation, is_hydrogen, rule)
    return None if fallback is None else (fallback, "")


def _contact_centroid(
    coordinates: np.ndarray,
    observation: Observation,
    is_hydrogen: np.ndarray,
    rule: PointRule,
) -> np.ndarray | None:
    """fdef で決まらなかったときの落としどころ: **接触原子の重心**。

    族名は付けない（`point_from_fdef` が偽になり、検索用の必須点から外れる）。
    接触は実在するので記録は残す。
    """
    try:
        return point_from_atoms(
            coordinates,
            observation.ligand_atoms,
            rule,
            is_hydrogen=is_hydrogen,
            feature_indices=observation.ligand_atoms,
        )
    except ValueError:
        # 原子が足りないなどで点が作れない。黙って誤った点を作らない。
        return None


def _points_for(
    rule: PointRule,
    coordinates: np.ndarray,
    observation: Observation,
    is_hydrogen: np.ndarray,
    features_by_atom: dict[int, dict[str, FdefCandidates]] | None = None,
    family: str = "",
) -> tuple[tuple[np.ndarray, str, tuple[int, ...]], ...]:
    """1 フレームぶんの点**すべて**と族名と、その点を決めた原子集合。

    `_point_for` と違い、**1 つの観測が複数の点を決めることを扱う**（カルボ
    キシラートの二座配位）。束ねる側はこちらを使う。`_point_for` は「1 点に
    決まるとき」の問いなので、決まらなければ接触原子の重心に落ちる — その
    重心が**どの原子の上にも無い座標**になるのが F2 の不具合だった
    （`_chosen_features` に実測）。

    原子集合を返すのは、**同じフレーム・同じフィーチャを 1 回しか数えない**
    ため（`_fdef_points` に実測）。
    """
    if features_by_atom and rule in (
        PointRule.FEATURE_CENTROID,
        PointRule.GROUP_CENTROID,
        PointRule.HEAVY_ATOM,
        PointRule.RING_CENTROID,
    ):
        found = _fdef_points(
            coordinates,
            observation,
            features_by_atom,
            family,
            match_observed_set=rule is PointRule.RING_CENTROID,
        )
        if found:
            return found
    fallback = _contact_centroid(coordinates, observation, is_hydrogen, rule)
    if fallback is None:
        return ()
    return ((fallback, "", tuple(int(index) for index in observation.ligand_atoms)),)
