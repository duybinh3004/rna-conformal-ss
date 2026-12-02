import os, re, glob, json
import numpy as np

# ---------- Dot-bracket (kể cả pseudoknot) -> danh sách cặp (0-based, i<j) ----------
OPEN, CLOSE = "([{<", ")]}>"

def dotbracket_to_pairs(db):
    stacks = {c: [] for c in OPEN}
    # chữ hoa/thường (Aa, Bb...) cũng là pseudoknot bậc cao
    letter = {}
    pairs = []
    for k, ch in enumerate(db):
        if ch in OPEN:
            stacks[ch].append(k)
        elif ch in CLOSE:
            o = OPEN[CLOSE.index(ch)]
            if not stacks[o]:
                raise ValueError(f"Ngoặc đóng thừa tại {k}")
            pairs.append((stacks[o].pop(), k))
        elif ch.isalpha():
            if ch.isupper():
                letter.setdefault(ch, []).append(k)
            else:
                st = letter.get(ch.upper(), [])
                if not st:
                    raise ValueError(f"Ký tự {ch} không có cặp mở tại {k}")
                pairs.append((st.pop(), k))
        elif ch in ".-_:,":
            continue
        else:
            raise ValueError(f"Ký tự lạ '{ch}' tại {k}")
    if any(stacks[c] for c in OPEN) or any(letter.values()):
        raise ValueError("Còn ngoặc mở chưa đóng")
    return sorted((min(a, b), max(a, b)) for a, b in pairs)

def check_pairs(pairs, L):
    seen = set()
    for i, j in pairs:
        assert 0 <= i < j < L, (i, j, L)
        assert i not in seen and j not in seen, f"base {i} hoặc {j} ghép >1 lần"
        seen.update((i, j))

def clean_seq(s):
    return s.upper().replace("T", "U")

# ---------- Lưu/đọc ma trận xác suất dạng thưa ----------
def save_sparse(path, L, i, j, p, thr=1e-4):
    i, j, p = map(np.asarray, (i, j, p))
    keep = p >= thr
    np.savez_compressed(path, L=np.int32(L), i=i[keep].astype(np.int32),
                        j=j[keep].astype(np.int32), p=p[keep].astype(np.float32))

def load_dense(path):
    d = np.load(path)
    L = int(d["L"]); P = np.zeros((L, L), dtype=np.float32)
    P[d["i"], d["j"]] = d["p"]
    return P  # tam giác trên, i<j

# ---------- RNAfold (ViennaRNA): xác suất McCaskill ----------
def rnafold_bpp(seq):
    import RNA
    fc = RNA.fold_compound(seq)
    ss, mfe = fc.mfe()
    fc.exp_params_rescale(mfe)
    fc.pf()
    bpp = np.array(fc.bpp())  # (L+1)x(L+1), chỉ số 1-based, tam giác trên
    L = len(seq)
    B = bpp[1:L+1, 1:L+1]
    i, j = np.nonzero(np.triu(B, 1))
    return L, i, j, B[i, j], ss

# ---------- Đọc file .bpp của MXfold2 (tự nhận dạng định dạng) ----------
def parse_bpp_file(path, L):
    with open(path) as f:
        lines = [ln.strip() for ln in f if ln.strip() and not ln.startswith(("#", ">"))]
    I, J, Pv = [], [], []
    def _is_num(t):
        try: float(t); return True
        except ValueError: return False
    toks0 = lines[0].split() if lines else []
    if len(toks0) >= 2 and not _is_num(toks0[1]):   # cột 2 là nucleotide -> dạng "i nuc j:p ..." 
        # Dạng kiểu CONTRAfold: "i nuc j:p j:p ..." (1-based)
        for ln in lines:
            toks = ln.split()
            a = int(toks[0]) - 1
            for t in toks[2:]:
                b, pv = t.split(":")
                b = int(b) - 1
                if b > a:
                    I.append(a); J.append(b); Pv.append(float(pv))
    else:
        M = np.loadtxt(lines, ndmin=2)
        if M.shape == (L + 1, L + 1):
            M = M[1:, 1:]
        if M.shape != (L, L):
            raise ValueError(f"Kích thước ma trận {M.shape} không khớp L={L}")
        M = np.maximum(M, M.T)
        I, J = np.nonzero(np.triu(M, 1)); Pv = M[I, J]
    return np.array(I), np.array(J), np.array(Pv)

# ---------- Chỉ số đánh giá nhanh ----------
def f1_pairs(pred, ref):
    pred, ref = set(map(tuple, pred)), set(map(tuple, ref))
    tp = len(pred & ref)
    if not pred and not ref:
        return 1.0
    prec = tp / len(pred) if pred else 0.0
    rec = tp / len(ref) if ref else 0.0
    return 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)

def threshold_pairs(P, thr=0.5):
    i, j = np.nonzero(P >= thr)
    return list(zip(i.tolist(), j.tolist()))
