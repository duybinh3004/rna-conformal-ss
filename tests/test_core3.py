import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np, pandas as pd
from conformal_core import *
from rna_utils import dotbracket_to_pairs
# 1) bộ đọc ngoặc có phân loại và cặp biểu diễn được
db = '((..[[..))..]]{..}'; seq = 'GCAAGCAAGCAAGCAAAC'
print(dotbracket_typed(db))
print('representable:', representable_pairs(db, seq))   # chỉ lớp () và chính tắc
# 2) round-trip pairs -> dotbracket -> pairs
rng = np.random.default_rng(0)
L = 60; allp = [(a, b) for a in range(L) for b in range(a + 4, L)]
pairs = []; used = set()
for k in rng.permutation(len(allp)):
    a, b = allp[k]
    if a not in used and b not in used: pairs.append((a, b)); used |= {a, b}
    if len(pairs) == 15: break
db2 = pairs_to_dotbracket(pairs, L)
assert sorted(dotbracket_to_pairs(db2)) == sorted(pairs), 'round-trip lỗi'
print('round-trip OK:', db2)
# 3) lofo3: Mondrian 2 chiều + công thức shift_part khi có tập tầm thường
exec(open('test_core2.py').read().split("rows = []")[0])   # dùng lại dữ liệu giả lập của test trước
rows = []
rows += lofo3(FNR, SIZE, Ls, nt, IRR, fams, 0.1, R=30, method='crc')
rows += lofo3(FNR, SIZE, Ls, nt, IRR, fams, 0.1, scores=[ent], Ks=[3], R=30, method='mondrian_entropy')
rows += lofo3(FNR, SIZE, Ls, nt, IRR, fams, 0.1, scores=[Ls, ent], Ks=[3, 3], R=30, method='mondrian_len_ent')
rows += lofo3(FNR, SIZE, Ls, nt, IRR, fams, 0.03, R=30, method='crc_alpha0.03')   # ép dùng tập tầm thường
t = summarize3(rows, ['method', 'family'])
print(t[['method','family','fnr','irr_eff','shift_part','trivial_rate','size_med','violates','trivial_family']].round(3).to_string(index=False))
assert (t.shift_part >= -1e-9).all(), 'shift_part âm -> công thức sai'
t['target'] = 'full'; t['model'] = 'fake'
print(method_summary(t, by=('target','model','method')).round(3))
