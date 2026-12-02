# Data files

Small derived files needed to reproduce the analysis without rerunning the filters:

| File | Content | Produced by |
|---|---|---|
| `clean_uids_trainsetAB_c0.8.txt` | ArchiveII identifiers kept after the 80% CD-HIT filter (2135) | notebook 02 |
| `clean_uids_trainsetAB_c0.9.txt` | same at 90% (2654) | notebook 02 |
| `leakage_filter_summary.csv` | sequences per family: `total`, `kept_80`, `removed_80`, `kept_90`, `removed_90` | notebook 02 |
| `bprna_new_clean_trainsetAB_c0.8.txt` | bpRNA-new identifiers kept after the 80% filter (5367) | notebook 05 |
| `bprna_new_families.csv` | bpRNA-new identifier, file name, Rfam region (`acc`, `s`, `e`), Rfam family, Rfam clan (empty if none; 12 families in 7 clans), Rfam release used | notebook 06 |

Identifiers `sXXXXX` (ArchiveII) and `bXXXXX` (bpRNA-new) are assigned in notebooks 01 and 05 in the order of the source files; ArchiveII identifiers map to the original `id` field of `multimolecule/archiveii` (column `orig_id`), and bpRNA-new identifiers to the original file names (column `orig` of `bprna_new_families.csv`).

Base-pair probability matrices (sparse `.npz`, one per sequence and predictor; 54 MB zipped) are archived separately on Zenodo: https://doi.org/10.5281/zenodo.24744511
