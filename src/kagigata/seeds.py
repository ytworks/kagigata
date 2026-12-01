"""ジョブごとの乱数の種。**種無しの RNG をどこにも置かない**（計画 §10）。

最下層に置くのは、層の都合である。種はドッキング（`stages/`）も MD の計画
（`runner/`）も要るので、どちらからも下向きに使えるところに無いと、
`stages` が `runner` を import することになる（層の検査がそれを捕まえた）。
"""

from __future__ import annotations

import hashlib

#: 導出した種の上限。**OpenMM の `setRandomNumberSeed` は符号付き 32 ビットを取る。**
#: 符号なし 32 ビットのまま渡すと、値が 2^31 を超えたジョブだけが
#: `OverflowError: argument 2 of type 'int'` で落ちる。実測で 4 レプリカのうち
#: 3 本が落ちた（残り 1 本は偶然 2^31 未満だった）。**半分のジョブが落ちる種類の
#: バグで、しかも run ごとに落ちる本数が変わる**ので、原因が見えにくい。
MAX_SEED = 2**31 - 1


def seed_for(seed: int, row_id: str, pose: int, replica: int, stage: str = "md") -> int:
    """ジョブごとの種を1つの `--seed` から決定的に導出する。

    **導出した種は全てマニフェストに記録する**（種無しの RNG をどこにも置かない）。
    同じ `--seed` なら同じ種になるので、run を再現できる。

    返す値は `1..MAX_SEED`。0 を避けるのは、**OpenMM が種 0 を「毎回ランダムに選べ」
    の意味に使う**ため。0 を渡すと、そのジョブだけ静かに再現しなくなる。
    """
    text = f"{seed}|{row_id}|{pose}|{replica}|{stage}"
    # hash() はプロセスごとに変わるので使えない。安定した値が要る。

    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % MAX_SEED + 1


__all__ = ["MAX_SEED", "seed_for"]
