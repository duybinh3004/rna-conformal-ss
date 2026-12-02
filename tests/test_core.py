import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np, pandas as pd
from conformal_core import *
rng = np.random.default_rng(1)
def make_seq(quality):
    L = int(rng.integers(60, 200)); m = int(0.3 * L)
    allp = [(a, b) for a in range(L) for b in range(a + 4, L)]
    idx = rng.choice(len(allp), size=m + 2 * L, replace=False)
    true = [allp[k] for k in idx[:m]]; decoy = [allp[k] for k in idx[m:]]
    pt = rng.beta(quality, 1.5, size=m)            # quality cao -> p của cặp thật cao
    pt[rng.random(m) < 0.03] = 0.0                  # 3% cặp thật bị bỏ hẳn (giống pseudoknot)
    pd_ = rng.beta(1, 6, size=len(decoy))
    pairs = true + decoy; p = np.concatenate([pt, pd_])
    keep = p >= 1e-4
    i = np.array([a for a, b in pairs])[keep]; j = np.array([b for a, b in pairs])[keep]
    return L, i, j, p[keep], true
fam_q = {'A': 6.0, 'B': 6.0, 'C': 6.0, 'D': 1.5}   # D là họ "khó", lệch phân phối
seqs, fams = [], []
for f, q in fam_q.items():
    for _ in range(150 if f != 'D' else 40):
        seqs.append(make_seq(q)); fams.append(f)
stats = [seq_stats(*s) for s in seqs]
FNR, SIZE = loss_matrices(stats)
Ls = np.array([s[2] for s in stats]); nt = np.array([s[3] for s in stats])
# kiểm tra tính đơn điệu
assert np.all(np.diff(FNR, axis=1) >= -1e-7), 'FNR phải không giảm theo tau'
assert np.all(np.diff(SIZE[:, 1:], axis=1) <= 0), 'SIZE phải không tăng theo tau'
print('irreducible miss (trung bình):', irreducible_miss(stats).mean().round(3))
for a in [0.05, 0.1, 0.2]:
    s = summarize(random_split(FNR, SIZE, Ls, nt, a, R=200), 'alpha')
    print('random split', s[['alpha','fnr','fnr_lo','fnr_hi','size_per_nt','tau','trivial_rate']].round(3).to_string(index=False, header=(a==0.05)))
s = summarize(lofo(FNR, SIZE, Ls, nt, fams, 0.1, R=200), 'family')
print(s[['family','n_test','fnr','fnr_lo','fnr_hi','size_per_nt','tau']].round(3))
rows, ece, brier = calibration_table([candidate_labels(s[1], s[2], s[3], s[4]) for s in seqs])
print('ECE', round(ece,3), 'Brier', round(brier,3))
# biên: n nhỏ -> tập tầm thường
print('k* với n=5, alpha=0.1:', crc_threshold(FNR[:5], 0.1))
