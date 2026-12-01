# Field Notes

A personal, interactive ML knowledge base. Every topic is a page you can **revise in about 2 minutes** (Quick Revise) or **study in depth**, with maths, live visualizations, runnable Python and self-tests.

Built with Astro 7 + Starlight, MDX, React islands, D3, Motion, CodeMirror 6, Pyodide, KaTeX and Pagefind. The output is fully static, so there is no backend.

## Run it

```bash
npm install
npm run dev        # http://localhost:4321 (search only works in a build, see below)
npm run build      # static site in dist/
npm run preview    # serve dist/, search included
npx astro check    # type-check .astro / .ts / .tsx
```

Requires Node 22+. Pyodide (Python + NumPy) is loaded from the jsDelivr CDN on the first **Run** click, so running code needs an internet connection.

## Project layout

```
src/
  content/docs/            notes (MDX). Folder = category, file = slug
    index.mdx              home: hero, topic map, due-for-revision, recent
    revise.mdx             revision queue
    graph.mdx              knowledge graph
    deep-learning/*.mdx    notes
  components/              Astro + React components (see below)
  overrides/               Starlight overrides: note header, Quick Revise + TL;DR, dark-by-default theme
  data/notes.ts            build-time index: notes, link graph, backlinks
  lib/                     client helpers (Pyodide singleton, storage, revision dates, linear algebra)
  snippets/<topic>/*.py    Python used by CodeRunner / Exercise (imported with ?raw)
  styles/theme.css         colour, type and layout tokens (dark + light)
  styles/note.css          component styles
  plugins/remark-base-links.mjs   prefixes /root/links with the deploy base path
_templates/topic.mdx       blank note with every section stubbed
```

## Add a new note

1. Copy `_templates/topic.mdx` to `src/content/docs/<category>/<slug>.mdx`. A new folder becomes a new sidebar group, which you add to `sidebar` in `astro.config.mjs` like `deep-learning`.
2. Fill in the frontmatter:

   ```yaml
   title: Attention Mechanism
   description: One-line summary          # used in previews, cards and search
   tags: [deep-learning, nlp]
   level: intermediate                    # beginner | intermediate | advanced
   prerequisites: [deep-learning/softmax] # slugs = path under src/content/docs
   related: [deep-learning/transformers]
   created: 2026-12-01
   last_reviewed: 2026-12-01
   review_interval_days: 7
   tldr:                                  # rendered at the top; supports `code`, **bold**, $math$
     - bullet
   key_formulas:                          # optional, shown with the TL;DR (KaTeX)
     - label: Scaled dot-product attention
       tex: \mathrm{softmax}(QK^\top/\sqrt{d_k})V
   ```

   Quote any YAML bullet that contains `: `, and double the backslashes inside quoted strings (`"$\\sqrt{d}$"`).

3. Write the body in this order: Intuition, Deep dive, Interactive visualizations, Step by step, Runnable code, Exercise, Gotchas, Flashcards, Connections, References. The header, Quick Revise toggle and TL;DR are generated from frontmatter.
4. Link other notes with root-relative Markdown links: `[softmax](/deep-learning/softmax/)`. These links feed backlinks, the graph and hover previews, and work under any base path.

Notes are discovered automatically. Backlinks, the topic map, the revision queue and the graph update at build time.

## Components in MDX

Import paths are relative to the note (for `src/content/docs/<category>/x.mdx`, use `../../../components/...`). React components need a `client:visible` directive so they load only when scrolled into view.

| Component | Usage |
| --- | --- |
| **Callout** | `<Callout variant="gotcha" title="Mask before softmax">…markdown…</Callout>`. Variants are `note`, `tip`, `gotcha` and `formula`. `gotcha` and `formula` stay visible in Quick Revise. |
| **CodeRunner** | `<CodeRunner client:visible code={src} title="file.py" />`. Use `import src from '../../../snippets/topic/file.py?raw'`. Supports Run, Reset, Copy, and Ctrl/⌘+Enter. Pyodide is shared across runners. |
| **Exercise** | `<Exercise client:visible title="…" starter={code} solution={code} hints={['…']}>Task text</Exercise>` |
| **Flashcards** | `<Flashcards client:visible deck="category/slug" cards={[{ q: '…', a: '…' }]} />`. Click or Space flips, ←/→ navigate, and verdicts are saved in localStorage. Strings support `$math$`; write `\\` for a backslash. |
| **AttentionHeatmap** | `<AttentionHeatmap client:visible sentence="…" maxTokens={10} caption="…" />` |
| **SoftmaxTemperature** | `<SoftmaxTemperature client:visible logits={[2, 1, 0.5]} labels={['a', 'b', 'c']} />` |
| **StepAnimation** | `<StepAnimation client:visible tokens={[…]} Q={[[…]]} K={[[…]]} V={[[…]]} steps={[{ title, caption } ×5]} />` |
| **SoftLookup** | Static diagram: `<SoftLookup query="…" entries={[{ key, value, weight }]} result="…" />` |
| **RelatedTopics** | `<RelatedTopics />` renders "Learn first" (prerequisites) and "Used in" (related) cards for the current note. |
| **Backlinks** | `<Backlinks />` renders "Notes that link here", from frontmatter and body links. |
| **GraphView** | `<GraphView height={540} />` is the D3 force graph (wraps `KnowledgeGraph.tsx`). |
| **RevisionQueue** | `<RevisionQueue />` or `<RevisionQueue compact limit={4} />` (wraps `ReviseDashboard.tsx`). |
| **ReviseButton** | Added automatically to every note header: shows the last-reviewed date and due status, plus a **Mark as revised** button. |

**Quick Revise:** the toggle (or the **Q** key) hides everything in a note except elements marked `data-qr-keep`: the TL;DR, `formula` callouts and `gotcha` callouts. The choice is remembered, and `?mode=quick` in the URL forces it on, which is how the revision queue links to notes.

**Revision dates:** "Mark as revised" stores today's date in this browser's localStorage. The due date is `max(last_reviewed, local date) + review_interval_days`. To make it permanent, update `last_reviewed` in the frontmatter.

## Deploy to GitHub Pages

1. Push this folder to a GitHub repository on the `main` branch.
2. In the repository, open **Settings → Pages → Build and deployment** and set **Source** to **GitHub Actions**.
3. The included workflow, `.github/workflows/deploy.yml`, builds with `SITE=https://<owner>.github.io` and `BASE_PATH=/<repo>` and publishes `dist/`. For a `<user>.github.io` repository, set `BASE_PATH: /` in the workflow.

To build for a sub-path locally:

```bash
BASE_PATH=/my-repo SITE=https://me.github.io npm run build
```

In Git Bash on Windows, prefix the command with `MSYS_NO_PATHCONV=1`, otherwise `/my-repo` is rewritten into a Windows path. PowerShell users can run `$env:BASE_PATH='/my-repo'; npm run build`.
