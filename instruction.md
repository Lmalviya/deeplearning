# Task: Build a demo of my interactive ML/AI notes website

I'm an AI/ML engineer. I learn new concepts daily, but older topics get blurry and revising them takes weeks because my notes are unstructured. I want a personal knowledge-base website where every topic is an interactive, well-designed web page that I can revise quickly or study in depth.

Build a **working demo** with ONE complete example note so I can judge the look, feel and navigation before adding more content. Quality over quantity: one excellent page is better than many half-done ones.

## Tech stack (use latest stable versions)
- **Astro** with the **Starlight** docs theme as the base (sidebar, search, dark/light mode)
- **MDX** for notes (markdown plus embedded components)
- **React** islands for interactive components (`client:visible` so they load only when scrolled into view)
- **D3** or **Observable Plot** for visualizations (no default-looking chart styling: theme them to the site)
- **Motion** (Framer Motion) for UI animations and step-through animations
- **Pyodide** for running Python (with NumPy) in the browser, loaded lazily only when the user clicks Run
- **CodeMirror 6** as the code editor
- **KaTeX** for math (remark-math + rehype-katex)
- **Pagefind** for search (Starlight includes it)
- Fully static output, deployable to GitHub Pages. No backend, no database.

## Folder structure
```
src/
  content/docs/
    index.mdx                  # home: topic map + "due for revision" list
    deep-learning/
      attention-mechanism.mdx  # THE complete example note
      softmax.mdx              # short stub (prerequisite, for linking)
      transformers.mdx         # short stub (uses attention, for linking)
    revise.mdx                 # revision dashboard
    graph.mdx                  # knowledge graph page
  components/
    QuickRevise.tsx
    Callout.astro
    CodeRunner.tsx
    AttentionHeatmap.tsx
    SoftmaxTemperature.tsx
    StepAnimation.tsx
    Exercise.tsx
    Flashcards.tsx
    RelatedTopics.astro
    Backlinks.astro
    KnowledgeGraph.tsx
    ReviseButton.tsx
  data/   # anything generated at build time (link graph, etc.)
_templates/topic.mdx           # blank template for future notes
```

## Note frontmatter (every note)
```yaml
title: Attention Mechanism
description: One-line summary
tags: [deep-learning, nlp, transformers]
level: intermediate          # beginner | intermediate | advanced
prerequisites: [deep-learning/softmax]
related: [deep-learning/transformers]
created: 2026-12-01
last_reviewed: 2026-12-01
review_interval_days: 7
tldr:
  - bullet 1
  - bullet 2
```

## Required layout of every note page (in this order)
1. **Header:** title, tags, level badge, estimated reading time, last-reviewed date
2. **⚡ Quick Revise toggle** (sticky, top of page): when ON, hide everything except the TL;DR, key formulas and "gotchas" callouts, so the whole topic can be revised in about 2 minutes. Remember the choice in localStorage (wrapped in try/catch).
3. **TL;DR / last-minute notes:** 5–10 bullets plus key formulas
4. **Intuition:** a plain-language analogy and one simple visual
5. **Deep dive:** long-form explanation with math (KaTeX), derivation and the "why"
6. **Interactive visualization(s)**
7. **Step-by-step animation** of the algorithm
8. **Runnable code:** from-scratch implementation
9. **Hands-on exercise:** task, editable code, hidden hints, hidden solution
10. **Gotchas / common mistakes** callouts
11. **Flashcards:** 5 self-test questions
12. **Connections:** prerequisites, related topics, backlinks ("notes that link here")
13. **References:** paper and resource links

## Components: detailed specs
- **CodeRunner:** CodeMirror editor with Python syntax highlighting, plus ▶ Run, Reset and Copy buttons. Lazy-load Pyodide plus NumPy on the first Run click and show a loading state ("Loading Python… ~10s first time"). Show stdout/stderr below in an output panel and show errors clearly. Share one Pyodide instance across all runners on the page. Keyboard shortcut: Ctrl/Cmd+Enter to run.
- **AttentionHeatmap:** the user edits a short sentence; show a token-by-token attention-weight heatmap (computed in JS with small fixed random Q/K matrices, or a precomputed example). Hover a cell to show the exact weight; clicking a query token highlights its row.
- **SoftmaxTemperature:** a slider for temperature (0.1–5) that animates a bar chart of the softmax output over 6 logits, so you can see sharp vs. flat distributions.
- **StepAnimation:** a step-through of scaled dot-product attention (Q·Kᵀ → scale by √d_k → softmax → ×V) with Prev/Next/Play controls. Each step shows the matrix shapes and highlights the active operation with smooth Motion transitions.
- **Exercise:** prompt text, an embedded CodeRunner, plus "Show hint" and "Show solution" (collapsed by default).
- **Flashcards:** flip cards (click or space to flip), next/prev controls, and "Got it" / "Review again" buttons that save to localStorage.
- **Callout:** variants note / tip / gotcha / formula, with distinct icons and colors.
- **RelatedTopics + Backlinks:** at build time, compute backlinks from the frontmatter and from internal links across all notes. Show prerequisite cards ("← Learn first"), related cards ("Used in →") and backlinks. Show a hover preview (title + description) on internal links.
- **KnowledgeGraph (graph page):** force-directed D3 graph of all notes, built from prereq/related/link edges. Color nodes by tag, size them by number of links; clicking a node opens the note; support zoom and pan.
- **ReviseButton + /revise page:** a "Mark as revised" button stores today's date in localStorage. The /revise page lists all notes sorted by due date (last_reviewed + interval, overridden by the localStorage date), flags overdue notes, and links to each note in Quick Revise mode (`?mode=quick`).
- **Home page:** a hero section, a topic map grouped by category, a "due for revision" panel, recently added notes, and the search bar.

## Example note content: Attention Mechanism
Write REAL, technically accurate content (not lorem ipsum):
- Motivation: the fixed-length context bottleneck in seq2seq RNNs
- The query/key/value intuition: attention as a "soft dictionary lookup"
- Scaled dot-product attention formula, and why we divide by √d_k (variance argument)
- Self-attention vs. cross-attention; masking (causal and padding)
- Multi-head attention: why multiple heads, and the shapes at each step
- Complexity O(n²·d) and its implications
- Code: scaled dot-product attention plus multi-head attention from scratch in NumPy, with shape-printing and a tiny worked example
- Exercise: implement a causal mask; the solution is hidden
- Gotchas: forgetting the scaling, mask applied after softmax, transposed K shapes, softmax over the wrong axis
- 5 flashcards; references (Bahdanau 2014, Vaswani et al. 2017 "Attention Is All You Need", The Illustrated Transformer)
Make softmax.mdx and transformers.mdx short stubs (TL;DR plus a few lines) so linking, backlinks and the graph can be demonstrated.

## Design direction
- Feel: a premium technical publication crossed with a modern dev tool (think Distill.pub plus Linear). Calm, focused, very readable for long paragraphs.
- Typography: a readable serif or humanist font for long-form body text, a clean sans for UI, a monospace with ligatures for code. Body text around 17–18px, line-height around 1.7, max reading width around 72ch.
- A distinctive but restrained color palette with one accent color, designed for BOTH dark and light mode (dark by default). Visualizations must use the site's theme colors and adapt to mode switching.
- Generous whitespace, subtle borders, soft shadows, smooth (not flashy) micro-interactions. Respect `prefers-reduced-motion`.
- Responsive: works well on a laptop and readable on a phone (visualizations scale down or become horizontally scrollable).
- Accessible: keyboard navigable, visible focus states, ARIA labels on controls, sufficient contrast.

## Engineering rules
- TypeScript, small and reusable components, no hard-coded content inside components (pass it via props/MDX).
- All interactivity must work in a static build (`astro build`). Nothing may break during SSR: guard `window`/`localStorage` access and wrap storage in try/catch.
- Lazy-load heavy things (Pyodide, D3 graph) only when needed.
- No console errors or warnings in the browser.
- Add the `_templates/topic.mdx` template with every section stubbed, plus a short README covering: how to run, how to add a new note, how to use each component in MDX, and how to deploy to GitHub Pages.

## Done = all of these verified
1. `npm run build` succeeds with zero errors.
2. Run the dev/preview server and actually test in a browser (use Playwright if available): every page loads; Quick Revise toggles; the code runner executes NumPy code and shows output; heatmap, slider and step animation respond; flashcards flip; backlinks show on softmax.mdx; graph nodes navigate; the /revise page lists notes; search finds "attention".
3. Check both dark and light mode and a ~390px mobile width; take screenshots and fix anything that looks broken or cramped.
4. Give me a short summary of what was built, how to run it, and anything that didn't work.