"""投入構造 1 つの幾何スコア。**MD のスコアとは別の量で、別の版定数を持つ。**

## 何を測っているか

「投入した 1 つの構造で、その接触の幾何が**宣言した 2 つのカットオフの窓**の
どこに入っているか」である。これは重要度でも親和性でも占有率でも持続性でもなく、
結合自由エネルギーへの寄与の測定でもない。

```
snapshot_score = w_geometry·Q_geom + w_strict·Q_strict + w_burial·Q_burial
```

**新しい閾値を 1 つも発明しない。** `Q_geom` と `Q_strict` が使うのは
`config/cutoffs.py` の出荷済みの 2 セット（presence と strict）だけである。
発明したのは重みと、`Q_burial` の飽和面積の 3 つで、どれも判断であることを
`docs/configuration.md` に書いた。

## 比べてはいけないもの

- **MD の `score`。** 入力も式も版定数も違う。
- **別の受容体のスナップショット。** `Q_burial` は受容体に固有である。
- **別の生成器が作ったポーズ。** `Q_geom` の窓の中心度はドッキングの目的関数と
  部分的に同じものを見ているので、生成器の優劣は判定できない。
"""

from __future__ import annotations

import math
from typing import Any, Final

from ..config.cutoffs import PRESENCE_CUTOFFS, STRICT_CUTOFFS

#: 角度の窓を持つカットオフの鍵。**種ごとに名前が違う。**
#:
#: 複数の窓を持つ相互作用では FrameRecord.angles に保存した名前で照合する。
_ANGLE_KEYS: Final[tuple[str, ...]] = (
    "DHA_angle",
    "angle",
    "AXD_angle",
    "XAR_angle",
    "plane_angle",
    "normal_to_centroid_angle",
)


def _angle_windows(cutoffs: dict[str, Any]) -> list[tuple[float, float]]:
    windows: list[tuple[float, float]] = []
    for key in _ANGLE_KEYS:
        value = cutoffs.get(key)
        if isinstance(value, tuple | list) and len(value) == 2:
            windows.append((float(value[0]), float(value[1])))
    return windows


def _distance_margin(distance: float, presence: float, strict: float) -> float | None:
    """距離が presence と strict の間のどこにあるか。0 = presence の端、1 = strict。

    **presence の外は 0**（検出されているので普通は起きないが、再出力で
    カットオフが変わっていれば起きる）。strict より内側は 1 で飽和させる。
    """
    if not math.isfinite(distance) or presence <= strict:
        return None
    return max(0.0, min(1.0, (presence - distance) / (presence - strict)))


def _angle_margin(
    angle: float, presence: tuple[float, float], strict: tuple[float, float]
) -> float | None:
    """角度が presence の窓と strict の窓の間のどこにあるか。

    **窓なので両端で測る。** strict の窓の中なら 1、presence の窓の外なら 0、
    間なら近い端からの線形。
    """
    if not math.isfinite(angle):
        return None
    p_lo, p_hi = presence
    s_lo, s_hi = strict
    if angle < p_lo or angle > p_hi:
        return 0.0
    if s_lo <= angle <= s_hi:
        return 1.0
    if angle < s_lo:
        span = s_lo - p_lo
        return max(0.0, min(1.0, (angle - p_lo) / span)) if span > 0 else 1.0
    span = p_hi - s_hi
    return max(0.0, min(1.0, (p_hi - angle) / span)) if span > 0 else 1.0


def geometry_margin(
    interaction: str, distance: float, angle: float, angles: tuple[tuple[str, float], ...] = ()
) -> float | None:
    """1 観測の窓の中心度。**距離と角度の弱い方を採る**（保守側）。

    カットオフの表に無い種（再出力で版が動いた場合）は `None`。
    """
    presence = PRESENCE_CUTOFFS.get(interaction)
    strict = STRICT_CUTOFFS.get(interaction)
    if not presence or not strict:
        return None

    margins: list[float] = []
    p_distance, s_distance = presence.get("distance"), strict.get("distance")
    if p_distance is not None and s_distance is not None:
        value = _distance_margin(float(distance), float(p_distance), float(s_distance))
        if value is not None:
            margins.append(value)

    p_windows, s_windows = _angle_windows(presence), _angle_windows(strict)
    measured = dict(angles)
    if len(p_windows) == 1 and len(s_windows) == 1:
        value = _angle_margin(float(angle), p_windows[0], s_windows[0])
        if value is not None:
            margins.append(value)
    elif len(p_windows) > 1:
        for key, window in presence.items():
            if not key.endswith("_angle") or key not in strict:
                continue
            value = _angle_margin(measured.get(key, float("nan")), window, strict[key])
            if value is None:
                return None
            margins.append(value)
    return min(margins) if margins else None


def burial_of(
    row: dict[str, Any], burial_a2: dict[str, float], saturate_a2: float
) -> tuple[float | None, float | None]:
    """(Q_burial, 覆われた面積 Å²)。相手残基が引けなければ両方 `None`。

    **絶対面積で測る。** 相対値（その残基の露出のうち何割を覆ったか）は実測で
    順位を反転させた — 元の露出が 6.4 Å² しかない PHE13 が 1.0000 になり、
    7 倍の 43.6 Å² を覆われた ARG17 が 0.4265 になった。相対値が測っているのは
    **その残基の事前の埋没度**であって接触の広がりではない。
    """
    from .residue_metrics import residue_key

    chain = str(row.get("protein_chain") or "").strip()
    resseq = row.get("protein_resseq")
    if not chain or resseq in ("", None):
        return None, None
    try:
        key = residue_key(chain, resseq, str(row.get("protein_icode") or ""))
    except (TypeError, ValueError):  # pragma: no cover - 番号は整数で入る
        return None, None
    area = burial_a2.get(key)
    if area is None:
        return None, None
    return max(0.0, min(1.0, float(area) / saturate_a2)), round(float(area), 2)


def group_metrics(group: Any) -> dict[str, Any]:
    """1 つの接触の `Q_*` と `snapshot_score`。

    **`Q_strict` は原子対を単位にする。** `occupancy_strict` と `geom_quality` は
    フレームを数えるので 1 構造では二値になるが、`count=True` で全ての原子対の
    組み合わせが記録に残っているので、そこを数えれば階調がある。

    **`n_pair_observations` はスコアに入れない。** 線形に入れると、環の疎水接触
    （1 フレームで最大 12 対）が常に H 結合（1 対）に勝つ — protocol が禁じた
    種をまたぐ順位付けそのものになる。列には出す（素の値を見せる）。
    """
    records = list(getattr(group, "records", ()) or ())
    # 同一の原子対が二つの点を決めても観測は一つ。
    records = list(
        {
            (getattr(r, "run_id", ""), getattr(r, "frame", 0), r.observation_id)
            if getattr(r, "observation_id", None) is not None
            else ("legacy", i): r
            for i, r in enumerate(records)
        }.values()
    )
    interaction = str(getattr(group, "interaction", "") or "")
    out: dict[str, Any] = {"n_pair_observations": len(records)}

    if records:
        out["Q_strict"] = round(sum(1 for r in records if r.strict) / len(records), 6)
        margins = [
            value
            for value in (
                geometry_margin(interaction, r.distance_a, r.angle_deg, getattr(r, "angles", ()))
                for r in records
            )
            if value is not None
        ]
        if margins:
            out["Q_geom"] = round(sum(margins) / len(margins), 6)
    return out


def score_of(metrics: dict[str, Any], config: Any) -> float | None:
    """重み付き和。**計算できた項が 1 つも無ければ `None`。**

    欠けた項を 0 で埋めない（測っていないものを「最低」として扱うことになる）。
    計算できた項の重みで再正規化して 0-1 に収める。
    """
    settings = config.snapshot
    terms = (
        (metrics.get("Q_geom"), settings.w_geometry),
        (metrics.get("Q_strict"), settings.w_strict),
        (metrics.get("Q_burial"), settings.w_burial),
    )
    usable = [(float(value), float(weight)) for value, weight in terms if value is not None]
    total = sum(weight for _value, weight in usable)
    if not usable or total <= 0:
        return None
    return round(sum(value * weight for value, weight in usable) / total, 6)


__all__ = ["burial_of", "geometry_margin", "group_metrics", "score_of"]
