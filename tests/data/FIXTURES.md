{
  "generated_by": "tests/data/make_fixtures.py",
  "note": "元の PDB はコミットしない（tests/data/_raw は追跡しない）",
  "sources": {
    "complex_apart.pdb": "RCSB 4INS chains A+B, chain B translated 40 A",
    "complex_touching.pdb": "RCSB 4INS chains A+B (insulin)",
    "crystal_contact.pdb": "RCSB 1CRN chain A duplicated into a small, crystal-packing-like contact (negative control)",
    "membrane_dimer.pdb": "RCSB 1AFO chains A+B, model 1 (glycophorin A TM dimer)",
    "receptor.pdb": "RCSB 1CRN chain A (crambin, 46 residues)",
    "with_metal.pdb": "RCSB 1CRN chain A + one synthetic Zn"
  },
  "why_real_structures": "手書きの PDB は MDAnalysis の結合認識を破綻させ、RDKit の MolFromSequence 由来は PDBFixer が全重原子を欠けていると報告して 最小化が NaN になった。実在の構造なら原子名・末端・連結が本物で、PDBFixer が欠け原子 0 で通る"
}
