import os, re, glob
from collections import Counter

RF_RE = re.compile(r'RF\d{5}')


def read_bpseq_full(path):
    """Đọc BPSEQ: trả về (chuỗi, danh sách cặp 0-based i<j, các dòng tiêu đề)."""
    seq, partner, header = [], [], []
    with open(path, errors='ignore') as f:
        for ln in f:
            t = ln.split()
            if len(t) == 3 and t[0].isdigit() and t[2].lstrip('-').isdigit():
                seq.append(t[1].upper()); partner.append(int(t[2]))
            elif ln.strip():
                header.append(ln.strip())
    seq = ''.join(seq).replace('T', 'U')
    pairs = sorted({(k, q - 1) for k, q in enumerate(partner) if q > 0 and q - 1 > k})
    return seq, pairs, header


def find_bprna_new(root):
    """Tìm file danh sách hoặc thư mục của bpRNA-new trong thư mục đã giải nén."""
    lsts = [p for p in glob.glob(f'{root}/**/*.lst', recursive=True)
            if re.search(r'bprna.?new', os.path.basename(p), re.I)]
    dirs = [p for p in glob.glob(f'{root}/**/', recursive=True)
            if re.search(r'bprna.?new', os.path.basename(os.path.dirname(p)), re.I)]
    return sorted(lsts), sorted(dirs)


def bprna_new_files(root):
    from leak_utils import resolve
    lsts, dirs = find_bprna_new(root)
    if lsts:
        out = []
        for lst in lsts:
            for ln in open(lst):
                if ln.strip():
                    p = resolve(ln, lst, root)
                    if p: out.append(p)
        return sorted(set(out)), lsts, dirs
    out = []
    for d in dirs:
        out += [p for p in glob.glob(f'{d}/**/*', recursive=True)
                if os.path.isfile(p) and p.lower().endswith(('.bpseq', '.bps', '.ct'))]
    return sorted(set(out)), lsts, dirs


def detect_family(path, header):
    """Tìm mã họ Rfam (RFxxxxx) trong tên file hoặc dòng tiêu đề; không có thì trả về None."""
    for s in [os.path.basename(path)] + header:
        m = RF_RE.search(s)
        if m:
            return m.group(0)
    return None


def family_count_table(fams):
    c = Counter(fams)
    sizes = Counter(c.values())
    return c, sizes
