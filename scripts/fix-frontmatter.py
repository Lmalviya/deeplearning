"""Quote plain list items under tldr:/quick_gotchas:/tags-like keys so ': ' or backticks
inside them cannot break YAML. Safe to run repeatedly.  Usage: python scripts/fix-frontmatter.py [files...]"""
import json, sys, re, glob
files = sys.argv[1:] or glob.glob('src/content/docs/**/*.mdx', recursive=True)
LIST_KEYS = ('tldr:', 'quick_gotchas:')
changed = 0
for f in files:
    s = open(f, encoding='utf-8').read()
    m = re.match(r'---\r?\n(.*?)\r?\n---', s, re.S)
    if not m: continue
    lines = m.group(1).split('\n'); out = []; in_list = False
    for ln in lines:
        if re.match(r'^[A-Za-z_]+:', ln):
            in_list = ln.strip() in LIST_KEYS
        elif in_list and re.match(r'^  - ', ln):
            item = ln[4:]
            fully_quoted = len(item) > 1 and item[0] in '"\'' and item.rstrip()[-1] == item[0]
            if not fully_quoted:
                ln = '  - ' + json.dumps(item, ensure_ascii=False)
        # key_formulas tex values: single-quote (YAML single quotes keep backslashes literal)
        tm = re.match(r'^(\s+tex: )(.*)$', ln)
        if tm and tm.group(2) and not tm.group(2).startswith(("'", '"', '|', '>')):
            ln = tm.group(1) + "'" + tm.group(2).replace("'", "''") + "'"
        out.append(ln)
    fm = '\n'.join(out)
    if fm != m.group(1):
        s = s[:m.start(1)] + fm + s[m.end(1):]
        open(f, 'w', encoding='utf-8').write(s); changed += 1
print('quoted list items in', changed, 'file(s)')
