#!/bin/bash
cd /home/claude/rev/w
python3 - <<'P'
parts=['p1_head','p1_intro_related','p1_problem','p2_method','p3_results1','p4_results2','bib']
open('/home/claude/rev/w/proj/research_paper_revised.tex','w').write(''.join(open(f'/home/claude/rev/w/parts/{p}.tex').read()+'\n' for p in parts))
P
cp tables/*.tex proj/tables/; cp figs_new/*.pdf proj/figures/ 2>/dev/null
[ -f proj/figures/f_rl_policies.pdf ] || true
cd proj && for i in 1 2 3; do pdflatex -interaction=nonstopmode research_paper_revised.tex > tex.log 2>&1; done
grep -n "^!\|Undefined\|undefined\|multiply" tex.log | head; echo "overfull: $(grep -c Overfull tex.log)"; pdfinfo research_paper_revised.pdf | grep Pages
pdftoppm -r 50 -png research_paper_revised.pdf pw
python3 - <<'P'
from PIL import Image; import numpy as np, glob
for f in sorted(glob.glob('/home/claude/rev/w/proj/pw-*.png')):
    im=np.array(Image.open(f).convert('L')); h,w=im.shape
    def low(x0,x1):
        rows=np.where((im[:,x0:x1]<200).sum(1)>0)[0]; rows=rows[rows<h*0.93]; return rows.max()/h if len(rows) else 0
    l,r=low(0,w//2),low(w//2,w)
    print(f.split('pw-')[1][:2], '%.2f %.2f'%(l,r), '  <-- gap' if min(l,r)<0.8 else '')
P
