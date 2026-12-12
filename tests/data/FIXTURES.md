{
  "generated_by": "tests/data/make_fixtures.py",
  "note": "元の PDB はコミットしない（tests/data/_raw は追跡しない）",
  "sources": {
    "complex_apart.pdb": "RCSB 4INS chains A+B, chain B translated 40 A",
    "complex_touching.pdb": "RCSB 4INS chains A+B (insulin)",
    "crystal_contact.pdb": "RCSB 1CRN chain A duplicated into a small, crystal-packing-like contact (negative control)",
    "ligand_posed.sdf": "runs/ff-verify（クランビン表面 + ベンザミジン）の AutoDock Vina ポーズ 0 を そのままコピーしたもの。**本物のドッキング出力**で、入力 PDB （receptor.pdb）と同じ座標系にある。合成した配置より確かなのは、原子の順序・水素・結合次数・形式電荷が本番経路が書いたものそのままだから。実測: 17 原子（重原子 9）、受容体重原子との最短 2.968 A、5 A 以内の接触 78 対、8 A 以内の受容体重原子 91 個（RigidCore は 12 個以上の主鎖重原子を要求する）",
    "membrane_dimer.pdb": "RCSB 1AFO chains A+B, model 1 (glycophorin A TM dimer)",
    "receptor.pdb": "RCSB 1CRN chain A (crambin, 46 residues)",
    "with_metal.pdb": "RCSB 1CRN chain A + one synthetic Zn"
  },
  "why_real_structures": "手書きの PDB は MDAnalysis の結合認識を破綻させ、RDKit の MolFromSequence 由来は PDBFixer が全重原子を欠けていると報告して 最小化が NaN になった。実在の構造なら原子名・末端・連結が本物で、PDBFixer が欠け原子 0 で通る"
}
