"""Lõi conformal cho dự đoán cấu trúc bậc hai RNA.

Đơn vị khả hoán (exchangeable) là CHUỖI RNA, không phải cặp base.
Tập dự đoán ở ngưỡng tau:  C_tau(x) = {(i,j): p_ij >= tau};  tau = 0 nghĩa là lấy mọi cặp i<j (tập tầm thường).
Hàm mất mát của một chuỗi:  FNR(tau) = tỉ lệ cặp base thật có p < tau  (tau = 0 -> FNR = 0).
Conformal risk control (Angelopoulos et al.): chọn tau lớn nhất sao cho
    n/(n+1) * R_hat(tau) + B/(n+1) <= alpha,   B = 1
=> E[FNR] <= alpha trên chuỗi mới, nếu chuỗi mới khả hoán với tập hiệu chỉnh.
"""
import numpy as np

# Lưới ngưỡng: 0 (tập tầm thường) + lưới mịn trên [1e-4, 1]
TAUS = np.unique(np.concatenate([[0.0], np.linspace(1e-4, 1.0, 2000)])).astype(np.float64)


# ---------- Thống kê từng chuỗi ----------
def seq_stats(L, i, j, p, true_pairs):
    """Trả về (p_true đã sắp xếp, p_all đã sắp xếp, L, số cặp thật)."""
    pmap = {(int(a), int(b)): float(v) for a, b, v in zip(i, j, p)}
    p_true = np.sort(np.array([pmap.get((a, b), 0.0) for a, b in true_pairs], dtype=np.float64))
    p_all = np.sort(np.asarray(p, dtype=np.float64))
    return p_true, p_all, int(L), len(true_pairs)


def loss_matrices(stats, taus=TAUS):
    """FNR[n,k] và SIZE[n,k] (số cặp trong tập) cho mọi chuỗi n và ngưỡng k."""
    N, K = len(stats), len(taus)
    FNR = np.zeros((N, K), dtype=np.float32)
    SIZE = np.zeros((N, K), dtype=np.float64)
    for n, (pt, pa, L, m) in enumerate(stats):
        if m > 0:
            FNR[n] = np.searchsorted(pt, taus, side="left") / m       # tỉ lệ p_true < tau
        SIZE[n] = len(pa) - np.searchsorted(pa, taus, side="left")     # số cặp có p >= tau
        SIZE[n, taus == 0.0] = L * (L - 1) / 2                         # tau = 0: mọi cặp
    FNR[:, taus == 0.0] = 0.0
    return FNR, SIZE


def irreducible_miss(stats, floor=1e-4):
    """Tỉ lệ cặp thật mà mô hình gán p < floor: chỉ bao được bằng tập tầm thường."""
    return np.array([np.mean(pt < floor) if m > 0 else 0.0 for pt, pa, L, m in stats])


# ---------- Conformal risk control ----------
def crc_threshold(FNR_cal, alpha, B=1.0):
    """Chỉ số k* của ngưỡng lớn nhất thỏa điều kiện CRC (FNR không giảm theo tau)."""
    n = FNR_cal.shape[0]
    R = FNR_cal.mean(axis=0)
    ok = (n / (n + 1)) * R + B / (n + 1) <= alpha
    if not ok[0]:
        return 0                      # n quá nhỏ so với alpha: dùng tập tầm thường
    # R không giảm theo tau -> tập khả thi là đoạn đầu; lấy phần tử cuối của đoạn đó
    bad = np.flatnonzero(~ok)
    return int(bad[0] - 1) if bad.size else len(ok) - 1


def evaluate(FNR, SIZE, Ls, n_true, idx, k):
    """Chỉ số trên tập idx ở ngưỡng k."""
    L = Ls[idx]
    return dict(fnr=float(FNR[idx, k].mean()),
                size_per_nt=float((SIZE[idx, k] / L).mean()),
                size_over_true=float((SIZE[idx, k] / np.maximum(n_true[idx], 1)).mean()),
                trivial=float(k == 0))


# ---------- E2: chia ngẫu nhiên và leave-one-family-out ----------
def random_split(FNR, SIZE, Ls, n_true, alpha, R=200, cal_frac=0.5, seed=0):
    rng = np.random.default_rng(seed); N = FNR.shape[0]; out = []
    for r in range(R):
        perm = rng.permutation(N); c = int(cal_frac * N)
        cal, test = perm[:c], perm[c:]
        k = crc_threshold(FNR[cal], alpha)
        out.append(dict(rep=r, alpha=alpha, tau=float(TAUS[k]), **evaluate(FNR, SIZE, Ls, n_true, test, k)))
    return out


def lofo(FNR, SIZE, Ls, n_true, families, alpha, R=200, cal_frac=0.5, seed=0):
    """Mỗi họ lần lượt làm tập kiểm tra; hiệu chỉnh trên tập con ngẫu nhiên của các họ còn lại.
    Mỗi lần lặp còn bootstrap tập kiểm tra để khoảng tin cậy phản ánh cả cỡ mẫu nhỏ."""
    rng = np.random.default_rng(seed); out = []
    fams = np.asarray(families)
    for f in np.unique(fams):
        test_all = np.flatnonzero(fams == f); other = np.flatnonzero(fams != f)
        for r in range(R):
            cal = rng.choice(other, size=int(cal_frac * len(other)), replace=False)
            test = rng.choice(test_all, size=len(test_all), replace=True)
            k = crc_threshold(FNR[cal], alpha)
            out.append(dict(family=f, n_test=len(test_all), rep=r, alpha=alpha, tau=float(TAUS[k]),
                            **evaluate(FNR, SIZE, Ls, n_true, test, k)))
    return out


def summarize(rows, by):
    """Trung bình và khoảng 2,5%–97,5% cho fnr, size_per_nt."""
    import pandas as pd
    df = pd.DataFrame(rows)
    g = df.groupby(by)
    res = g.agg(fnr=("fnr", "mean"), fnr_lo=("fnr", lambda x: np.quantile(x, 0.025)),
                fnr_hi=("fnr", lambda x: np.quantile(x, 0.975)),
                size_per_nt=("size_per_nt", "mean"), size_over_true=("size_over_true", "mean"),
                tau=("tau", "mean"), trivial_rate=("trivial", "mean"))
    if "n_test" in df.columns:
        res["n_test"] = g["n_test"].first()
    return res.reset_index()


# ---------- E1: calibration ----------
def calibration_table(stats_pairs, n_bins=15):
    """stats_pairs: list (p_candidates, labels) mỗi chuỗi. Trả về bảng bin và ECE."""
    P = np.concatenate([a for a, _ in stats_pairs]); Y = np.concatenate([b for _, b in stats_pairs])
    edges = np.linspace(0, 1, n_bins + 1)
    b = np.clip(np.digitize(P, edges[1:-1]), 0, n_bins - 1)
    rows, ece = [], 0.0
    for k in range(n_bins):
        m = b == k
        if m.sum() == 0:
            continue
        conf, acc = P[m].mean(), Y[m].mean()
        ece += m.sum() / len(P) * abs(acc - conf)
        rows.append(dict(bin_lo=edges[k], bin_hi=edges[k + 1], n=int(m.sum()), mean_p=conf, frac_true=acc))
    return rows, float(ece), float(np.mean((P - Y) ** 2))


def candidate_labels(i, j, p, true_pairs):
    t = set((int(a), int(b)) for a, b in true_pairs)
    y = np.array([(int(a), int(c)) in t for a, c in zip(i, j)], dtype=np.float64)
    return np.asarray(p, dtype=np.float64), y


# =====================================================================
# Phần mở rộng (Bước 3b)
# =====================================================================
def apply_floor(i, j, p, floor=1e-3):
    """Áp cùng một ngưỡng sàn cho mọi mô hình (MXfold2 chỉ in 3 chữ số thập phân)."""
    p = np.asarray(p); keep = p >= floor
    return np.asarray(i)[keep], np.asarray(j)[keep], p[keep]


def irr_vector(stats):
    """Tỉ lệ cặp thật không có trong danh sách ứng viên (p dưới sàn) của từng chuỗi."""
    return np.array([np.mean(pt <= 0) if m > 0 else 0.0 for pt, pa, L, m in stats])


def calibration_metrics(stats_pairs, n_bins=15, pmin=0.1):
    """ECE chuẩn (bin đều), ECE trên vùng p >= pmin, adaptive ECE (bin cùng số lượng), Brier."""
    P = np.concatenate([a for a, _ in stats_pairs]); Y = np.concatenate([b for _, b in stats_pairs])
    def _ece(P, Y, edges):
        b = np.clip(np.searchsorted(edges[1:-1], P, side='right'), 0, len(edges) - 2)
        e = 0.0
        for k in range(len(edges) - 1):
            m = b == k
            if m.any():
                e += m.sum() / len(P) * abs(Y[m].mean() - P[m].mean())
        return float(e)
    ece = _ece(P, Y, np.linspace(0, 1, n_bins + 1))
    hi = P >= pmin
    ece_hi = _ece(P[hi], Y[hi], np.linspace(pmin, 1, n_bins + 1)) if hi.any() else np.nan
    q = np.unique(np.quantile(P, np.linspace(0, 1, n_bins + 1)))
    ece_ad = _ece(P, Y, q) if len(q) > 2 else np.nan
    return dict(ece=ece, ece_p_ge_0_1=ece_hi, ece_adaptive=ece_ad, brier=float(np.mean((P - Y) ** 2)),
                n_pairs=int(len(P)), frac_true=float(Y.mean()))


def pairing_entropy(L, i, j, p):
    """Entropy trung bình theo nucleotide của phân bố bắt cặp (gồm cả khả năng không bắt cặp).
    Tính được cho mọi chuỗi mới, không cần cấu trúc thật -> dùng làm điểm 'độ khó'."""
    i = np.asarray(i, int); j = np.asarray(j, int); p = np.asarray(p, float)
    H = np.zeros(L); S = np.zeros(L)
    plogp = np.where(p > 0, -p * np.log(np.clip(p, 1e-12, 1)), 0.0)
    np.add.at(H, i, plogp); np.add.at(H, j, plogp)
    np.add.at(S, i, p); np.add.at(S, j, p)
    q = np.clip(1 - S, 1e-12, 1)
    H += -q * np.log(q)
    return float(H.mean())


def evaluate2(FNR, SIZE, Ls, n_true, IRR, idx, ks):
    """Như evaluate nhưng mỗi chuỗi có thể có ngưỡng riêng (ks: mảng chỉ số ngưỡng theo chuỗi)."""
    ks = np.broadcast_to(np.asarray(ks), idx.shape)
    L = Ls[idx]
    return dict(fnr=float(FNR[idx, ks].mean()), irr=float(IRR[idx].mean()),
                size_per_nt=float((SIZE[idx, ks] / L).mean()),
                size_over_true=float((SIZE[idx, ks] / np.maximum(n_true[idx], 1)).mean()),
                trivial=float(np.mean(ks == 0)))


def lofo2(FNR, SIZE, Ls, n_true, IRR, families, alpha, groups=None, score=None, K=1,
          R=200, cal_frac=0.5, seed=0, method='crc'):
    """Leave-one-group-out tổng quát.
    groups: nhãn nhóm để loại khỏi tập hiệu chỉnh (mặc định = họ). Kết quả báo cáo theo HỌ.
    score, K: Mondrian theo độ khó -- chia tập hiệu chỉnh thành K bin theo phân vị của score,
              mỗi bin có ngưỡng CRC riêng; chuỗi kiểm tra vào bin theo score của nó."""
    rng = np.random.default_rng(seed); out = []
    fams = np.asarray(families); grp = fams if groups is None else np.asarray(groups)
    for f in np.unique(fams):
        test_all = np.flatnonzero(fams == f)
        g = grp[test_all[0]]
        other = np.flatnonzero(grp != g)
        for r in range(R):
            cal = rng.choice(other, size=int(cal_frac * len(other)), replace=False)
            test = rng.choice(test_all, size=len(test_all), replace=True)
            if K <= 1 or score is None:
                k = crc_threshold(FNR[cal], alpha); ks = np.full(len(test), k)
            else:
                edges = np.quantile(score[cal], np.linspace(0, 1, K + 1))[1:-1]
                bc = np.searchsorted(edges, score[cal], side='right')
                bt = np.searchsorted(edges, score[test], side='right')
                kb = np.array([crc_threshold(FNR[cal[bc == b]], alpha) if np.any(bc == b) else 0 for b in range(K)])
                ks = kb[bt]
            out.append(dict(family=f, n_test=len(test_all), rep=r, alpha=alpha, method=method,
                            tau=float(TAUS[ks].mean()), **evaluate2(FNR, SIZE, Ls, n_true, IRR, test, ks)))
    return out


def summarize2(rows, by):
    import pandas as pd
    df = pd.DataFrame(rows); g = df.groupby(by)
    res = g.agg(fnr=("fnr", "mean"), fnr_lo=("fnr", lambda x: np.quantile(x, 0.025)),
                fnr_hi=("fnr", lambda x: np.quantile(x, 0.975)), irr=("irr", "mean"),
                size_per_nt=("size_per_nt", "mean"), size_over_true=("size_over_true", "mean"),
                tau=("tau", "mean"), trivial_rate=("trivial", "mean"), n_test=("n_test", "first"),
                **({} if "alpha" in by else {"alpha": ("alpha", "first")})).reset_index()
    res["shift_part"] = res.fnr - res.irr          # phần do dịch chuyển phân phối / hiệu chỉnh
    res["violates"] = res.fnr_lo > res.alpha       # cả khoảng 95% nằm trên alpha
    return res


# =====================================================================
# Phần mở rộng (Bước 3c)
# =====================================================================
CANONICAL = {"AU", "UA", "GC", "CG", "GU", "UG"}


def dotbracket_typed(db):
    """Như dotbracket_to_pairs nhưng giữ loại ngoặc: trả về list (i, j, ký_hiệu_mở)."""
    OPEN_, CLOSE_ = "([{<", ")]}>"
    stacks = {c: [] for c in OPEN_}; letters = {}; out = []
    for k, ch in enumerate(db):
        if ch in OPEN_:
            stacks[ch].append(k)
        elif ch in CLOSE_:
            o = OPEN_[CLOSE_.index(ch)]; out.append((stacks[o].pop(), k, o))
        elif ch.isalpha():
            if ch.isupper():
                letters.setdefault(ch, []).append(k)
            else:
                out.append((letters[ch.upper()].pop(), k, ch.upper()))
    return sorted(out)


def crossing(a, b):
    (i, j), (k, l) = a, b
    return i < k < j < l or k < i < l < j


def representable_pairs(db, seq):
    """Cặp mà RNAfold/MXfold2 biểu diễn được: thuộc lớp ngoặc tròn (không pseudoknot) và chính tắc."""
    typed = dotbracket_typed(db)
    nested = [(i, j) for i, j, t in typed if t == "("]
    # kiểm tra: lớp '()' phải không cắt nhau
    for x in range(len(nested)):
        for y in range(x + 1, min(len(nested), x + 50)):
            assert not crossing(nested[x], nested[y]), "lớp () có cặp cắt nhau"
    return [(i, j) for i, j in nested if seq[i] + seq[j] in CANONICAL]


def pairs_to_dotbracket(pairs, L):
    """Tạo dot-bracket nhiều lớp từ danh sách cặp (dùng cho kiểm thử)."""
    layers = []
    for p in sorted(pairs):
        for lay in layers:
            if not any(crossing(p, q) for q in lay):
                lay.append(p); break
        else:
            layers.append([p])
    s = ["."] * L; br = ["()", "[]", "{}", "<>"] + [c + c.lower() for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]
    assert len(layers) <= len(br), "quá nhiều lớp pseudoknot"
    for n, lay in enumerate(layers):
        for i, j in lay:
            s[i], s[j] = br[n][0], br[n][1]
    return "".join(s)


def _bins(score_cal, score_test, K):
    edges = np.quantile(score_cal, np.linspace(0, 1, K + 1))[1:-1]
    return np.searchsorted(edges, score_cal, side="right"), np.searchsorted(edges, score_test, side="right")


def evaluate3(FNR, SIZE, Ls, n_true, IRR, idx, ks):
    ks = np.broadcast_to(np.asarray(ks), idx.shape)
    nontriv = ks > 0
    sz = SIZE[idx, ks] / np.maximum(n_true[idx], 1)
    return dict(fnr=float(FNR[idx, ks].mean()),
                irr_eff=float((IRR[idx] * nontriv).mean()),          # cặp 'không tránh được' chỉ bị bỏ sót khi tập không tầm thường
                size_over_true=float(sz.mean()), size_over_true_med=float(np.median(sz)),
                size_per_nt=float((SIZE[idx, ks] / Ls[idx]).mean()),
                trivial=float(np.mean(~nontriv)))


def lofo3(FNR, SIZE, Ls, n_true, IRR, families, alpha, groups=None, scores=None, Ks=None,
          R=200, cal_frac=0.5, seed=0, method="crc"):
    """LOFO với Mondrian nhiều chiều: scores = [mảng điểm 1, mảng điểm 2, ...], Ks = [K1, K2, ...].
    Bin = tổ hợp các bin phân vị theo từng điểm (tính trên tập hiệu chỉnh)."""
    rng = np.random.default_rng(seed); out = []
    fams = np.asarray(families); grp = fams if groups is None else np.asarray(groups)
    ok_seq = n_true > 0                                                   # bỏ chuỗi không có cặp mục tiêu
    for f in np.unique(fams):
        test_all = np.flatnonzero((fams == f) & ok_seq)
        if len(test_all) == 0:
            continue
        other = np.flatnonzero((grp != grp[test_all[0]]) & ok_seq)
        for r in range(R):
            cal = rng.choice(other, size=int(cal_frac * len(other)), replace=False)
            test = rng.choice(test_all, size=len(test_all), replace=True)
            if not scores:
                ks = np.full(len(test), crc_threshold(FNR[cal], alpha))
            else:
                bc = np.zeros(len(cal), int); bt = np.zeros(len(test), int); mult = 1
                for sc, K in zip(scores, Ks):
                    c, t = _bins(sc[cal], sc[test], K); bc += c * mult; bt += t * mult; mult *= K
                kb = np.array([crc_threshold(FNR[cal[bc == b]], alpha) if np.any(bc == b) else 0
                               for b in range(mult)])
                ks = kb[bt]
            out.append(dict(family=f, n_test=len(test_all), rep=r, alpha=alpha, method=method,
                            tau=float(TAUS[ks].mean()), **evaluate3(FNR, SIZE, Ls, n_true, IRR, test, ks)))
    return out


def summarize3(rows, by):
    import pandas as pd
    df = pd.DataFrame(rows); g = df.groupby(by)
    extra = {} if "alpha" in by else {"alpha": ("alpha", "first")}
    res = g.agg(fnr=("fnr", "mean"), fnr_lo=("fnr", lambda x: np.quantile(x, 0.025)),
                fnr_hi=("fnr", lambda x: np.quantile(x, 0.975)), irr_eff=("irr_eff", "mean"),
                size_over_true=("size_over_true", "mean"), size_med=("size_over_true_med", "mean"),
                trivial_rate=("trivial", "mean"), tau=("tau", "mean"), n_test=("n_test", "first"),
                **extra).reset_index()
    res["shift_part"] = res.fnr - res.irr_eff
    res["violates"] = res.fnr_lo > res.alpha
    res["trivial_family"] = res.trivial_rate > 0.5            # 'đạt' nhờ tập tầm thường thì không tính là đạt
    res["excess"] = np.maximum(0, res.fnr - res.alpha)
    return res


def method_summary(fam_tab, by=("target", "model", "alpha", "method"), nmin=30):
    """Tóm tắt theo phương pháp: số họ vi phạm, số họ phải dùng tập tầm thường, mức vượt TB,
    FNR họ tệ nhất (n >= nmin), trung vị kích thước tập (trung vị qua các họ)."""
    by = list(by); big = fam_tab[fam_tab.n_test >= nmin]
    a = fam_tab.groupby(by).agg(n_violating=("violates", "sum"), n_trivial=("trivial_family", "sum"),
                                mean_excess=("excess", "mean"), median_set_size=("size_med", "median"))
    b = big.groupby(by).agg(worst_fnr=("fnr", "max"))
    return a.join(b)
