import os, re, glob, subprocess
import pandas as pd

def read_bpseq(path):
    """Đọc chuỗi từ file BPSEQ (bỏ qua dòng tiêu đề)."""
    seq = []
    with open(path, errors='ignore') as f:
        for ln in f:
            t = ln.split()
            if len(t) == 3 and t[0].isdigit() and t[2].lstrip('-').isdigit():
                seq.append(t[1].upper())
    return ''.join(seq).replace('T', 'U')

def find_lists(root, name):
    """Tìm file danh sách (vd TrainSetA.lst) trong thư mục đã giải nén."""
    return sorted(p for p in glob.glob(f'{root}/**/*', recursive=True)
                  if os.path.isfile(p) and re.search(rf'{name}[^/]*\.lst$', os.path.basename(p), re.I))

def resolve(entry, lst_path, root):
    """Đường dẫn trong .lst có thể tương đối với file .lst, với gốc giải nén, hoặc với thư mục cha."""
    entry = entry.strip().split()[0]
    cands = [entry, os.path.join(os.path.dirname(lst_path), entry), os.path.join(root, entry)]
    d = os.path.dirname(lst_path)
    for _ in range(3):
        d = os.path.dirname(d); cands.append(os.path.join(d, entry))
    for c in cands:
        if os.path.isfile(c):
            return c
    base = os.path.basename(entry)                       # cuối cùng: tìm theo tên file
    hits = glob.glob(f'{root}/**/{base}', recursive=True)
    return hits[0] if hits else None

def load_train_set(root, name):
    lists = find_lists(root, name)
    if not lists:
        raise FileNotFoundError(f'Không tìm thấy {name}*.lst trong {root}')
    seqs, missing = {}, 0
    for lst in lists:
        for ln in open(lst):
            if not ln.strip():
                continue
            p = resolve(ln, lst, root)
            if p is None:
                missing += 1; continue
            s = read_bpseq(p)
            if s:
                seqs[f'{name}|{os.path.basename(p)}'] = s
    return seqs, lists, missing

def write_fasta(d, path, to_dna=True):
    with open(path, 'w') as f:
        for k, s in d.items():
            f.write(f'>{k}\n{s.replace("U", "T") if to_dna else s}\n')

WORD = {0.8: 5, 0.85: 5, 0.9: 8, 0.95: 10}

def cdhit_2d(train_fa, test_fa, out, c=0.8, threads=0):
    """Giữ lại chuỗi trong test_fa KHÔNG giống chuỗi nào trong train_fa từ ngưỡng c trở lên."""
    cmd = ['cd-hit-est-2d', '-i', train_fa, '-i2', test_fa, '-o', out, '-c', str(c), '-n', str(WORD[c]),
           '-r', '0', '-M', '0', '-T', str(threads), '-d', '0', '-l', '10']
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-2000:])
    keep = [ln[1:].split()[0] for ln in open(out) if ln.startswith('>')]
    return keep
