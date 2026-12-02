# Conformal risk control for RNA secondary structure under family shift

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24744308.svg)](https://doi.org/10.5281/zenodo.24744308)

Code for the paper

> B. D. Doan, "Conformal Guarantees for RNA Secondary Structure Prediction Break Under Family-Level Distribution Shift," submitted to *IEEE Transactions on Computational Biology and Bioinformatics*, 2026.

We turn base-pair probabilities from **RNAfold** (ViennaRNA 2.8.0) and **MXfold2** (v1.0.0) into base-pair sets with a controlled per-sequence false negative rate (conformal risk control, CRC). We then test whether the guarantee holds on RNA families that were not used for calibration:

- **ArchiveII**, after removing sequences with ≥ 80% identity to MXfold2's training data (TrainSetA/B), evaluated leave-one-family-out;
- **bpRNA-new** (newer Rfam families), calibrated on ArchiveII and evaluated per family, and leave-one-family-out within bpRNA-new (excluding families of the same Rfam clan).

We also compare standard CRC with difficulty-stratified (Mondrian) CRC using sequence length and mean pairing entropy.

## Repository layout

```
src/
  rna_utils.py        dot-bracket/BPSEQ parsing, RNAfold base-pair probabilities, sparse storage, F1
  conformal_core.py   loss matrices, CRC threshold, Mondrian strata, LOFO and evaluation, summaries
  leak_utils.py       reading MXfold2 training sets, CD-HIT-EST-2D leakage filter
  bprna_utils.py      reading bpRNA-new, Rfam family detection
notebooks/            the analysis, in the order it was run (Google Colab)
  01_base_pair_probabilities.ipynb            ArchiveII; RNAfold and MXfold2 probabilities
  02_training_set_leakage_filter.ipynb        CD-HIT-EST-2D against TrainSetA/B (80% and 90%)
  03_crc_archiveii_leave_one_family_out.ipynb random splits, LOFO, Mondrian CRC, floors
  04_archiveii_figures_tables.ipynb           Figs. 1-2, Tables I-III, Figs. S2-S3
  05_bprna_new_data_and_probabilities.ipynb   bpRNA-new parsing, leakage filter, probabilities, F1 check
  06_bprna_new_rfam_families.ipynb            Rfam family assignment from region coordinates
  07_bprna_new_external_validation.ipynb      cross-dataset and within-bpRNA-new tests, Fig. 3, Table IV
  08_supplementary_tables_figures.ipynb       Tables S1-S6, Fig. S1, collects figures
  exploratory/                                earlier runs before leakage filtering (not used in the paper)
tests/                synthetic-data checks of conformal_core (run: python tests/test_core.py)
data/                 filtered sequence identifiers and family assignments (see data/README.md)
                      base-pair probability matrices: https://doi.org/10.5281/zenodo.24744511
```

The notebooks were written for teaching and contain explanations in Vietnamese; code, variable names and outputs are in English.

## Reproducing the results

1. Open the notebooks in Google Colab in numerical order. Notebooks 01 and 05 need a GPU runtime (MXfold2); the others run on CPU.
2. All notebooks read and write under `BASE = '/content/drive/MyDrive/rna_conformal'` on Google Drive. Change `BASE` to run elsewhere.
3. Each notebook installs what it needs (`ViennaRNA`, `mxfold2` from GitHub, `cd-hit` via apt) and writes the helper modules from `src/` to the runtime.

Approximate run times on Colab: 01 ~1 h (T4 GPU), 02 ~10 min, 03 ~40 min per configuration, 05 ~1 h (T4 GPU), 07 ~45 min, others a few minutes.

## Data sources

| Data | Source |
|---|---|
| ArchiveII (3975 sequences) | Hugging Face `multimolecule/archiveii` |
| MXfold2 training sets TrainSetA/B and bpRNA-new | Zenodo [10.5281/zenodo.4430150](https://doi.org/10.5281/zenodo.4430150) (`mxfold2-data.tar.gz`, MD5 `45a4d51f01517dd782216920ccc510b7`) |
| Rfam region and clan tables | Rfam 14.2 / 14.10 / CURRENT, `ftp.ebi.ac.uk/pub/databases/Rfam/` |

## Main settings

- Loss: per-sequence false negative rate of the set {(i, j): p_ij ≥ τ}; τ = 0 is the trivial set of all pairs.
- Threshold grid: {0} ∪ 2000 evenly spaced values in [1e-4, 1].
- Probability floors: RNAfold 1e-4, MXfold2 0.01 (MXfold2 does not report lower probabilities); common floor 0.01 as sensitivity analysis.
- Leakage filter: `cd-hit-est-2d -c 0.8 -n 5 -r 0 -M 0 -d 0 -l 10` against TrainSetA ∪ TrainSetB.
- Mondrian strata: tertiles of length and/or mean pairing entropy on the calibration set (K = 3, or 3 × 3).
- A family *violates* the guarantee when the lower end of its 95% bootstrap interval of FNR exceeds α. Aggregate statistics use families with n ≥ 30.

## Citation

See `CITATION.cff`. Please cite the paper once published.

## License

MIT (code). The datasets keep their original licences.
