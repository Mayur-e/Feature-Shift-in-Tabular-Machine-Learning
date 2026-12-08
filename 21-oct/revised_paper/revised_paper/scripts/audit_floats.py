import re, subprocess, sys
pdf = sys.argv[1]
n = int(re.search(r'Pages:\s+(\d+)', subprocess.run(['pdfinfo', pdf], capture_output=True, text=True).stdout).group(1))
pages = [subprocess.run(['pdftotext', '-f', str(i), '-l', str(i), pdf, '-'], capture_output=True, text=True).stdout for i in range(1, n + 1)]
def r2i(r):
    v = {'I': 1, 'V': 5, 'X': 10, 'L': 50}; t = 0
    for a, b in zip(r, r[1:] + ' '): t += -v[a] if v.get(b, 0) > v[a] else v[a]
    return t
cap_t, cap_f = {}, {}
for p, tx in enumerate(pages, 1):
    for m in re.finditer(r'^TABLE ([IVXL]+)\s*$', tx, re.M): cap_t.setdefault(r2i(m.group(1)), p)
    for m in re.finditer(r'^Fig\. (\d+)\.', tx, re.M): cap_f.setdefault(int(m.group(1)), p)
def refs(kind):
    out = {}
    for p, tx in enumerate(pages, 1):
        body = re.sub(r'^TABLE [IVXL]+\s*$.*?\n\n', '', tx, flags=re.M | re.S)
        body = re.sub(r'^Fig\. \d+\..*?\n\n', '', body, flags=re.M | re.S)
        pat = r'Tables? ((?:[IVXL]+(?:[,–\-]| and |\s)*)+)' if kind == 't' else r'Figs?\. ?((?:\d+(?:[,–\-]| and |\s)*)+)'
        for m in re.finditer(pat, body):
            for tok in re.findall(r'[IVXL]+' if kind == 't' else r'\d+', m.group(1)):
                k = r2i(tok) if kind == 't' else int(tok); out.setdefault(k, p)
    return out
rt, rf = refs('t'), refs('f')
bad = 0
for kind, caps, rr in [('Table', cap_t, rt), ('Fig.', cap_f, rf)]:
    for k in sorted(caps):
        fr = rr.get(k); flag = ''
        if fr is None: flag = '  <-- NEVER REFERENCED'; bad += 1
        elif caps[k] < fr: flag = '  <-- caption on EARLIER page than first reference'; bad += 1
        print(f'{kind} {k:2d}: caption p{caps[k]:2d}, first ref p{fr}{flag}')
print('issues:', bad)
