import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np, pandas as pd
from conformal_core import *
rng = np.random.default_rng(1)
def make_seq(quality, irr):
    L = int(rng.integers(60, 200)); m = int(0.3 * L)
    allp = [(a, b) for a in range(L) for b in range(a + 4, L)]
    idx = rng.choice(len(allp), size=m + 2 * L, replace=False)
    true = [allp[k] for k in idx[:m]]; decoy = [allp[k] for k in idx[m:]]
    pt = rng.beta(quality, 1.5, size=m); pt[rng.random(m) < irr] = 0.0
    pd_ = rng.beta(1, 6 if quality > 3 else 3, size=len(decoy))   # họ khó: nhiễu cũng cao hơn -> entropy cao
    pairs = true + decoy; p = np.concatenate([pt, pd_])
    i = np.array([a for a, b in pairs]); j = np.array([b for a, b in pairs])
    i, j, p = apply_floor(i, j, p)
    return L, i, j, p, true
spec = {'A': (6, .01, 150), 'B': (6, .01, 150), 'C': (4, .03, 100), 'D': (1.5, .10, 60), 'E': (2, .05, 60)}
seqs, fams = [], []
for f, (q, irr, n) in spec.items():
    for _ in range(n): seqs.append(make_seq(q, irr)); fams.append(f)
fams = np.array(fams)
stats = [seq_stats(*s) for s in seqs]; FNR, SIZE = loss_matrices(stats)
Ls = np.array([s[2] for s in stats], float); nt = np.array([s[3] for s in stats]); IRR = irr_vector(stats)
ent = np.array([pairing_entropy(*s[:4]) for s in seqs])
print('entropy theo họ:', pd.Series(ent).groupby(fams).mean().round(3).to_dict())
rows = []
rows += lofo2(FNR, SIZE, Ls, nt, IRR, fams, 0.1, R=50, method='crc')
rows += lofo2(FNR, SIZE, Ls, nt, IRR, fams, 0.1, score=ent, K=3, R=50, method='mondrian_entropy')
rows += lofo2(FNR, SIZE, Ls, nt, IRR, fams, 0.1, score=Ls, K=3, R=50, method='mondrian_length')
s = summarize2(rows, ['method', 'family'])
print(s[['method','family','fnr','fnr_lo','fnr_hi','irr','shift_part','size_per_nt','violates']].round(3).to_string(index=False))
# kiểm tra tách FNR: irr <= fnr khi không tầm thường
assert (s.irr <= s.fnr + 1e-9).all()
# nhóm họ: giữ D và E cùng nhóm
grp = np.where(np.isin(fams, ['D', 'E']), 'DE', fams)
g = summarize2(lofo2(FNR, SIZE, Ls, nt, IRR, fams, 0.1, groups=grp, R=50, method='grouped'), ['method','family'])
print(g[['family','fnr','violates']].round(3).to_string(index=False))
st = [candidate_labels(s[1], s[2], s[3], s[4]) for s in seqs]
print(calibration_metrics(st))
