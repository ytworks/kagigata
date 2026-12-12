"""リガンドの各部位が**持っている** fdef フィーチャの一覧を記録に残す。

**観測した接触と、部位が持つ特徴は別の情報である。** 出力の行は
「MD 中にこの接触がどれだけ持続したか」であり、観測しなかった特徴の行は
出ない（出したら測っていない制約を主張することになる）。しかし
**「その部位に無い」と「その run で接触として観測されなかった」は別**なので、
区別して記録しないと読み手に区別が付かない。

同じ考え方で `analysis/charges.py` の割り当てを `provenance.json` に残している
（「塩橋が出ない」と「塩橋が検出できない」を区別するため。`docs/protocol.md`）。

## 直した 2 つの実測（ファーマコフォア抽出のレビュー F1・F3）

- **F1** メチルアンモニウムの N は fdef に `Donor` と `PosIonizable` の両方を
  持つ。相手を中性アセトアミドに替えると一覧は `Donor` 1 行になる。接触として
  観測されたのは H 結合だけなので行はそれで正しいが、**その N が陽イオンでも
  あること**がどこにも残らなかった。設計では「この窒素を中性のアミドに
  置き換えられるか」の答えが変わる。
- **F3** グアニジニウムの N には単原子の `PosIonizable`（`PosN`）があり、基
  全体の中心にも `PosIonizable`（`Guanidine`）がある。点は**飛ばないほう**を
  使うので基中心を採る（計画 §3.2。片方の N を使うとフレームごとに 2.3 Å
  跳ぶ）。この選択は意図したものだが、**単原子の候補が記録から消えていた**。
  kagiana は同じ fdef で候補分子を探すので、どちらの定義で照合すべきかは
  消費側が知るべき情報である。

**出力の列は変えない。** 記録は `provenance.json` の `ligand_features` に入る。
"""

from __future__ import annotations

from typing import Any

#: 1 つの部位について記録するフィーチャの上限。
#:
#: 芳香環の炭素は `Aromatic` / `Hydrophobe` / `LumpedHydrophobe` に属し、
#: 多環系では候補が増える。記録が肥大しても読めないので切る。切ったことは
#: `n_truncated` で言う（黙って落とさない）。
MAX_FEATURES_PER_SITE = 24


def _names_of(universe: Any, indices: Any) -> list[str]:
    """部分集合トポロジの原子番号 → 原子名。"""
    atoms = getattr(universe, "atoms", ())
    return [
        str(atoms[int(index)].name).strip() for index in indices if 0 <= int(index) < len(atoms)
    ]


def _fdef_inventory(ligand_template: Any) -> dict[int, list[tuple[str, str, tuple[int, ...]]]]:
    """リガンドの原子番号（部分集合トポロジ）→ [(族, 型, その原子集合), …]。

    `pharm/features.py` の `fdef_feature_weights` は**族**しか残さない
    （点の座標を出すのに型は要らない）。ここでは型も残す — `PosN` と
    `Guanidine` はどちらも族 `PosIonizable` で、どちらの定義で照合するかで
    座標が 1.2 Å 変わる。
    """
    molecule = getattr(ligand_template, "molecule", None)
    parents = getattr(ligand_template, "parent_indices", None)
    if molecule is None or parents is None:
        return {}
    to_parent = [int(value) for value in parents]
    if molecule.GetNumAtoms() != len(to_parent):
        return {}
    try:
        import os

        from rdkit import RDConfig
        from rdkit.Chem import ChemicalFeatures

        factory = ChemicalFeatures.BuildFeatureFactory(
            os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
        )
        features = list(factory.GetFeaturesForMol(molecule))
    except Exception:  # pragma: no cover - フィーチャが引けないことは致命ではない
        return {}

    # **鎖をまたぐ結合を切られた原子を含むフィーチャは落とす**
    # （`analysis/fdef_points` と `analysis/candidates` と同じ判定）。
    #
    # レビュー指摘 3 巡目 [P2]: 候補の表からは消えたのに、**来歴には残っていた** —
    # `ligand_features.sites[].fdef_available` に `ZnBinder1`（SG,CB）、
    # `families_available_not_used_for_points` に `ZnBinder` が出る。
    # `used_for_points: false` は「採点に使っていない」としか言わないので、
    # 利用可能な特徴の一覧を読んだ人には**2 部位とも金属結合候補に見える**。
    #
    # 分割前の分子では硫黄にフィーチャが 1 件も当たらないので、これは分割の
    # 産物であって化学ではない。一覧にも出さない。
    severed = frozenset(int(index) for index in getattr(ligand_template, "severed_atoms", ()) or ())

    found: dict[int, list[tuple[str, str, tuple[int, ...]]]] = {}
    for feature in features:
        local = [int(index) for index in feature.GetAtomIds()]
        if any(index >= len(to_parent) for index in local):
            continue
        atoms = tuple(to_parent[index] for index in local)
        if severed.intersection(atoms):
            continue
        entry = (
            str(feature.GetFamily()),
            str(feature.GetType()),
            atoms,
        )
        for index in local:
            found.setdefault(to_parent[index], []).append(entry)
    return found


def ligand_feature_record(groups: list[Any], universe: Any, ligand_template: Any) -> dict[str, Any]:
    """出力に出た各部位が**持っている** fdef フィーチャと、観測した接触の種。

    部位は `(ligand_feature_id, 参加原子)` でまとめる。同じ部位が別の残基や
    別の相互作用種で複数の行になるので、観測した種はすべて並べる。
    """
    inventory = _fdef_inventory(ligand_template)
    if not inventory:
        return {"sites": [], "note": "リガンドの fdef フィーチャを引けなかった"}

    sites: dict[tuple[Any, ...], dict[str, Any]] = {}
    # 部位ごとに、**点を決めた fdef フィーチャの原子集合**。
    used_atoms: dict[tuple[Any, ...], set[tuple[str, tuple[int, ...]]]] = {}
    for group in groups:
        # **候補の行は数えない。** あれは主の行から導いたもので、観測した接触では
        # ない（`analysis/candidates.py`）。数えると「観測した種」に観測して
        # いない種が混ざる。
        if getattr(group, "candidate_of", None) is not None:
            continue
        indices = sorted(int(index) for index in getattr(group, "ligand_atom_indices", ()) or ())
        if not indices:
            continue
        key = (str(getattr(group, "ligand_feature_id", "") or ""), tuple(indices))
        used_atoms.setdefault(key, set()).update(
            (str(family), tuple(int(index) for index in atoms))
            for family, atoms in getattr(group, "point_feature_atoms", ()) or ()
        )
        site = sites.get(key)
        if site is None:
            # **その部位の原子が持つフィーチャを全部集める**（重複は除く）。
            available: dict[tuple[str, str, tuple[int, ...]], None] = {}
            for index in indices:
                for entry in inventory.get(index, ()):
                    available[entry] = None
            listed = sorted(available, key=lambda item: (item[0], item[1], item[2]))
            site = {
                "ligand_feature_id": key[0],
                "ligand_atom_names": ",".join(sorted(set(_names_of(universe, indices)))),
                # **部位が持つフィーチャ。** 観測とは独立。印は最後に付ける
                # （同じ部位の別の群が点に使っていることがある）。
                "_listed": listed[:MAX_FEATURES_PER_SITE],
                "n_truncated": max(0, len(listed) - MAX_FEATURES_PER_SITE),
                # **実際に観測した接触の種と、点を出した族。**
                "observed_interactions": [],
                "point_families": [],
            }
            sites[key] = site
        interaction = str(getattr(group, "interaction", "") or "")
        if interaction and interaction not in site["observed_interactions"]:
            site["observed_interactions"].append(interaction)
        # **出力列 `pharmacophore_type` と同じ決め方**（`exports/csv_out.py`）。
        family = str(getattr(group, "geometry_family", "") or "")
        if not family and interaction:
            from ..pharm.mapping import mapping_for

            try:
                family = str(mapping_for(interaction).pharmacophore_type or "")
            except Exception:  # pragma: no cover - 対応表に無い種は上流で除かれる
                family = ""
        if family and family not in site["point_families"]:
            site["point_families"].append(family)

    listed_sites: list[dict[str, Any]] = []
    for key, site in sites.items():
        site["observed_interactions"] = sorted(site["observed_interactions"])
        site["point_families"] = sorted(site["point_families"])
        chosen = used_atoms.get(key) or set()
        # **どの定義で点を置いたかを印で言う。** 族名が同じでも座標が違う
        # （`PosN` は N 1 個、`Guanidine` は基全体で 1.2 Å 離れている）。
        site["fdef_available"] = [
            {
                "family": family,
                "type": type_name,
                "atoms": ",".join(_names_of(universe, atoms)),
                "n_atoms": len(atoms),
                # **族と原子集合の両方で見る。** 原子集合だけで見ると、
                # メチルアンモニウムの N で `Donor` の点が `PosN` の印に
                # なった（どちらも同じ 1 原子）。
                "used_for_points": (family, atoms) in chosen,
            }
            for family, type_name, atoms in site.pop("_listed")
        ]
        # **持っているが点に使われていない族。** これが F1 / F3 の答えになる。
        used = set(site["point_families"])
        site["families_available_not_used_for_points"] = sorted(
            {entry["family"] for entry in site["fdef_available"]} - used
        )
        listed_sites.append(site)
    listed_sites.sort(key=lambda item: (item["ligand_feature_id"], item["ligand_atom_names"]))
    return {"sites": listed_sites}


__all__ = ["MAX_FEATURES_PER_SITE", "ligand_feature_record"]
