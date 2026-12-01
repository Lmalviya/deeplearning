"""Dump a notebook's markdown and code cells (no outputs, no images) as plain text.
Usage: python scripts/nb2txt.py <in.ipynb> <out.txt>"""
import json, sys, re
nb = json.load(open(sys.argv[1], encoding='utf-8'))
out = []
for i, c in enumerate(nb['cells']):
    src = ''.join(c['source'])
    src = re.sub(r'data:image/[^)"\s]+', '<image-data>', src)
    out.append(f"\n----- cell {i} [{c['cell_type']}] -----\n{src}")
open(sys.argv[2], 'w', encoding='utf-8').write('\n'.join(out))
