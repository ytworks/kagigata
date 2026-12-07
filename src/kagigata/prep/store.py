"""組み立てた系をディスクに置き、別プロセスで読み直す。

**なぜ要るか。** MD は 1 ジョブ 1 プロセスで走る（`runner/supervisor.py`）。子プロセスは
`kagigata stage md-run --job-id ...` として起動されるので、親のメモリにある
`BuiltSystem` を受け取れない。かつ**系はポーズごとに 1 回だけ組む**べきで、
レプリカごとに組み直してはいけない:

- 溶媒化と力場の割り当て（**特に AM1-BCC の電荷付与。AmberTools の `sqm` を外部
  プロセスで呼ぶ**）は秒〜分かかる。3 レプリカで 3 回払うのは無駄。
- より重要なのは、**組み直すと系が同一でなくなる**こと。`addSolvent` の水の配置は
  乱数に依る。レプリカ間で溶媒の配置が変わると、`sigma_between_run` に
  「溶媒配置の違い」が混ざり、再現性の指標が測りたいものを測らなくなる。
  レプリカが変えるのは**速度の種だけ**にする（計画 §6）。

したがって上流のステージがポーズごとに 1 回書き、MD の子プロセスが読む。

**保存形式。** 系は OpenMM の `XmlSerializer`（gzip）。トポロジは PDB。座標は
`.npy`。XML は系の全パラメータを含むので、力場の解決結果がそのまま固定される
（同じ系で再開したとき、力場の版が動いても系は動かない）。
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import ErrorCode, KagigataError
from ..files import atomic_write_bytes, atomic_write_json

#: 系を置くディレクトリの名前。**ポーズ単位**で、レプリカ間で共有する。
#: ここに置くのは層の都合で、頭部（`stages/`）とスーパーバイザ（`runner/`）の
#: 両方がこの名前を知る必要がある。
SYSTEM_DIRNAME = "system"

#: 保存するファイルの名前。再開の判定に使うので固定する。
SYSTEM_XML = "system.xml.gz"
TOPOLOGY_PDB = "topology.pdb"
POSITIONS_NPY = "positions.npy"
META_JSON = "system.json"


class SystemStoreError(KagigataError):
    """保存した系を読めない、または書けない。"""


def save_built(
    built: Any,
    directory: str | Path,
    *,
    ligand_indices: np.ndarray,
    prep: dict[str, Any] | None = None,
) -> Path:
    """`BuiltSystem` を `directory` に置く。アトミックに書く。

    `ligand_indices` を一緒に置くのは、MD の部分集合選択（`stages/md.py`）と
    解析の剛直コア選択が**同じ原子番号**を見る必要があるため。子プロセスで
    作り直すと、残基の並び順が同じでも番号付けが揺れ得る。

    `prep` には調製条件（pH など）を渡す。**系を使い回す前に設定と照合する
    ために要る** — レビュー指摘 [P1]: pH 7.4 で調製した系が pH 5.0 指定で
    再利用された。プロトン化は結果ではなく仮定なので、条件が違う系を
    使い回すと「設定したつもりの条件で計算していない」ことになる。
    """
    import openmm
    from openmm import app

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    atomic_write_bytes(
        directory / SYSTEM_XML,
        gzip.compress(openmm.XmlSerializer.serialize(built.system).encode("utf-8")),
    )

    topology_path = directory / TOPOLOGY_PDB
    # PDBFile.writeFile はファイルオブジェクトを取るので、一時名に書いて置き換える。
    temporary = topology_path.with_suffix(".pdb.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        app.PDBFile.writeFile(built.topology, built.positions, handle, keepIds=True)
    temporary.replace(topology_path)

    positions = _positions_array(built.positions)
    temporary_npy = directory / (POSITIONS_NPY + ".tmp")
    # **ファイルオブジェクトに書く。** `np.save` にパスを渡すと、拡張子が `.npy`
    # でないときに `.npy` を足す（`positions.npy.tmp` → `positions.npy.tmp.npy`）。
    # そのあとの `replace` が元の名前を探して落ちる。
    with temporary_npy.open("wb") as handle:
        np.save(handle, positions)
    temporary_npy.replace(directory / POSITIONS_NPY)

    atomic_write_json(
        directory / META_JSON,
        {
            "n_atoms": int(built.n_atoms),
            "has_membrane": bool(built.has_membrane),
            "ligand_indices": [int(index) for index in np.asarray(ligand_indices).ravel()],
            "provenance": built.provenance,
            # **調製条件。** 使い回す前にいまの設定と照合する。
            "prep": dict(prep or {}),
        },
    )
    return directory


def load_built(directory: str | Path) -> tuple[Any, np.ndarray, dict[str, Any]]:
    """保存した系を読む。`(BuiltSystem, ligand_indices, meta)` を返す。

    ここで落ちるときは、上流のステージが系を書いていないか、書き終える前に
    落ちている。どちらも「再実行すれば直る」ので、そう言う。
    """
    import openmm
    from openmm import app

    from .system import BuiltSystem

    directory = Path(directory)
    missing = [
        name
        for name in (SYSTEM_XML, TOPOLOGY_PDB, POSITIONS_NPY, META_JSON)
        if not (directory / name).exists()
    ]
    if missing:
        raise SystemStoreError(
            ErrorCode.RESUME_STATE_MISSING,
            f"{directory} に組み立てた系が無い（欠けている: {', '.join(missing)}）",
            "上流の系構築ステージを先に走らせること。"
            "途中で落ちた run なら、同じコマンドで再開すれば作り直される",
        )

    meta = json.loads((directory / META_JSON).read_text(encoding="utf-8"))
    system = openmm.XmlSerializer.deserialize(
        gzip.decompress((directory / SYSTEM_XML).read_bytes()).decode("utf-8")
    )
    topology = app.PDBFile(str(directory / TOPOLOGY_PDB)).getTopology()
    positions = np.load(directory / POSITIONS_NPY)

    if system.getNumParticles() != len(positions):
        raise SystemStoreError(
            ErrorCode.RESUME_STATE_MISSING,
            f"{directory} の系（{system.getNumParticles()} 粒子）と座標"
            f"（{len(positions)} 個）が合わない",
            "系の保存が途中で落ちている。その run の系ディレクトリを消して再実行すること",
        )

    from openmm import unit

    built = BuiltSystem(
        system=system,
        topology=topology,
        positions=positions * unit.nanometer,
        n_atoms=int(meta.get("n_atoms") or system.getNumParticles()),
        has_membrane=bool(meta.get("has_membrane", False)),
        provenance=dict(meta.get("provenance") or {}),
    )
    ligand_indices = np.array(meta.get("ligand_indices") or [], dtype=int)
    return built, ligand_indices, meta


def _positions_array(positions: Any) -> np.ndarray:
    """座標を nm 単位の `(n, 3)` 配列にする。"""
    from openmm import unit

    if unit.is_quantity(positions):
        return np.asarray(positions.value_in_unit(unit.nanometer), dtype=float)
    return np.asarray([[point.x, point.y, point.z] for point in positions], dtype=float)


__all__ = [
    "META_JSON",
    "POSITIONS_NPY",
    "SYSTEM_DIRNAME",
    "SYSTEM_XML",
    "TOPOLOGY_PDB",
    "SystemStoreError",
    "load_built",
    "save_built",
]
