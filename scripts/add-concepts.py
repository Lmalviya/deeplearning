"""Append concept entries to src/data/concepts.yaml (before `missing:`).
Usage: python scripts/add-concepts.py <<'YAML'
  - id: ...
YAML
"""
import sys, re
sys.stdin.reconfigure(encoding='utf-8')
p = 'src/data/concepts.yaml'
s = open(p, encoding='utf-8').read()
new = sys.stdin.read().rstrip() + '\n'
ids = re.findall(r'^\s*- id: (\S+)', new, re.M)
for i in ids:
    if re.search(rf'^\s*- id: {re.escape(i)}\s*$', s, re.M):
        sys.exit(f'duplicate id {i}')
s = s.replace('\nmissing:\n', '\n' + new + 'missing:\n', 1)
open(p, 'w', encoding='utf-8').write(s)
print('added', ', '.join(ids))
