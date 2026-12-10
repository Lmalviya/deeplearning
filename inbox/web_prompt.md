# Prompt: build "learn" pages for a new topic

> Paste this whole file as the first message of a new conversation, then add:
> **Topic(s):** … · **Notes:** paths in `inbox/` (or "none — write from scratch") · **Depth:** deep / high-level per page (optional)

---

You are working in my Astro + Starlight knowledge base (`src/content/docs`). My raw notes are markdown files in `inbox/` (older ones are in `archive/`). Build or rebuild the pages for the topic(s) I give below using the **learn format**, the same structure as the finished LoRA-family pages. Use these as the reference implementations and read them before writing:

- `src/content/docs/fine-tuning/peft/lora.mdx`: the gold standard for a deep page
- `src/content/docs/fine-tuning/peft/rslora.mdx`: a compact deep page
- `src/content/docs/fine-tuning/peft/adapters-prompt-prefix-tuning.mdx` and `loftq.mdx`: high-level pages
- `src/content/docs/fine-tuning/peft/choosing-lora-variant.mdx`: comparison and mental-model page
- `src/content/docs/fine-tuning/peft/lora-family-qna.mdx`: Q&A hub page

## Who it's for and why

I'm relearning ML after a long gap, for interviews. Each page must let me:
1. **relearn** the concept deeply from top to bottom (not just recall keywords);
2. **test myself** (checkpoints, test-yourself card, practice with spaced repetition);
3. **formulate interview answers** (five-part answers, scenario questions, traps).

## Sources: notes first

- **If I give notes:** they are the primary source. **Lose no information:** every heading, claim, number, formula, example, diagram and question in the notes must land somewhere on a page. Fill gaps (open questions, missing steps, missing numbers) from the original papers or official docs. Where my notes are wrong or outdated, state the correct value inline. If the mistake is common, add a `trap` callout explaining what goes wrong and why. Never use "corrected"/"updated" blocks, and never write "my notes say".
- **If I give no notes:** write the content from scratch at the same depth, from the original papers and official docs. Verify key numbers.
- Fact-check important numbers (paper results, memory figures, parameter counts) with a quick web pass. Show arithmetic so it can be checked.
- Keep a coverage list in a root-level `COVERAGE_<TOPIC>.md`. It maps each note section to a page and section, with status `kept` / `improved` / `fixed: reason` / `added`. Leave no "pending" rows at the end.

## Page structure (`format: learn`)

**Body, in this order:**
1. `## Before you start`: 1–3 `<Refresher title="…">` blocks for prerequisites (one short paragraph each, linking to the prerequisite page).
2. `## The problem`: what breaks without this idea, with concrete numbers.
3. `## The idea`: the core idea in plain words first, then the formula.
4. Topic sections (`##` / `###`), each building step by step: intuition → math → **worked example with real numbers** → what it costs or limits. **End every major section with a `<Checkpoint q="…">answer</Checkpoint>`.**
5. Callouts where they help: `<Callout variant="insight|trap|misconception" title="…">`. Use only these three variants.
6. One or more `<Redraw>` blocks wrapping the key diagram (Mermaid) or plot that I should be able to redraw from memory.
7. Usage: code (HF/PEFT/PyTorch), hyperparameters, when to use it, limits.
8. `## The whole idea in N lines`: a numbered 4–6 line summary.
9. A link to the comparison page, if one exists.

**Frontmatter** (schema in `src/content.config.ts`):
- `title`, `description` (1–2 plain sentences), `tags`, `format: learn`, `sidebar: { order: N }`, `level` (beginner/intermediate/advanced), `prerequisites`, `related`, `created`, `last_reviewed`, `review_interval_days`.
- `key_formulas`: each has `label`, `tex` and `symbols: [{ s, m }]` explaining every symbol.
- `recall`: the Test-yourself card:
  - `answer`: 2–3 paragraphs, the whole concept;
  - `chains`: claim → because;
  - `numbers`: meaning → value;
  - `traps`;
  - `redraw`: what to draw from memory.
- `references`: **external links only** (papers, official docs, good blogs). These become the Resources section.
- `practice`:
  - `recall` and `grill` cards, each with `q`, `type` (concept | why | compare | calculate | scenario | trap), `level` (1 basic, 2 medium, 3 hard) and an `a` answer.
    - Answers use the bold-labelled parts **Answer / Why / Example / Catch / Follow-up**, or a short bullet list.
    - Aim for about 5–8 recall and 4–6 grill cards on a deep page, and about 3 + 3 on a high-level page.
    - Every question in my notes becomes a card.
  - `runit`: 1–2 numpy snippets with `answer` and `tolerance`.
  - `breakit`: real failure incidents with `title`, `symptoms` and `postmortem`, when relevant.
  - `explain`: a "say it in under a minute" script.
- `changelog: []`.

**Do not include:** TL;DR or keyword lists, "corrected" or "updated" blocks, "Angles" tabs, "Connections" sections, or internal links in Resources.

## Writing style

- Plain English, short sentences, no jargon without a one-line explanation the first time. No clutter: every sentence teaches something.
- Concrete numbers everywhere (e.g. for a 7B model). Show worked arithmetic.
- Inline links to other site pages on first mention: `[Name](/area/topic/page/)`. They open in a new tab automatically. Link to the exact section (`#anchor`) when possible.
- **Overlap rule:** if another page already explains something, give a one-line reminder plus a link instead of repeating it.
- Interview angle built in: traps, "what would the interviewer ask next", and constraint → choice → mechanism → cost → check for "which would you use" questions.

## Depth

- **Deep page** (core topic): full derivation, multiple worked examples, an interactive visual where it helps, full practice set. Length is similar to `lora.mdx`.
- **High-level page** ("know it, not in depth"): the problem, the core idea, how it works in one diagram and a few formulas, the cost, when to use it, traps, and a smaller practice set. Length is similar to `loftq.mdx`. Merge several small related methods into **one** page when they're only needed at this level.
- **Overview / entry page:** short but complete. Why the area exists, the map of methods, one comparison table, and how to choose. Link out for details.
- If a topic family has several variants, also consider:
  - a **comparison and mental-model page**: one picture, side-by-side tables, a DecisionTree, combinations, and ScenarioDrill drills where "the problem changes";
  - a **Q&A hub page** with `qna_hub_slugs` and `<QnaHub />`.

## Components available

- **Learn components:** `src/components/learn/` (Refresher, Checkpoint, Redraw), `Callout.astro`, `DecisionTree.astro`, `ScenarioDrill.astro`, `QnaHub.astro`, `Stepper.astro`.
- **Visuals:** `src/components/viz/` (Mermaid, FunctionPlot, Calculator, QuantViz, VectorPlay, LowRank, FloatViz, NormAxes, OptimizerRace, KLFit, MaskGrid, BpeViz). Use `client:visible` on React islands. Check a component's props in its source before using it.

## Technical rules (learned the hard way)

- **Run-it code:**
  - It runs in Pyodide with **numpy and the standard library only** (no torch or scipy). Run every snippet locally and confirm it prints its stored `answer`.
  - The tolerance is relative, so **answers must be non-zero**.
- **FunctionPlot** expressions are JavaScript: use `**` for powers, not `^`.
- **LaTeX:** write it with the Edit/Write tools, not Python or shell heredocs (`\r`, `\t` and similar get mangled). In YAML, single-quote strings that contain backslashes.
- **Callout titles:** use single quotes when they contain double quotes (`title='"…"'`). Don't use `&quot;`.
- **Pages and slugs:**
  - Check that every linked slug exists.
  - When renaming or deleting pages, add redirects in `astro.config.mjs` `redirects`.
  - Update the matching entry in `src/data/concepts.yaml` (`id`, `title`, `path`, `definition`, `aliases`).
  - Update `related` / `prerequisites` and inline links on other pages.
- `format: learn` pages automatically get a sidebar tick box. Set `sidebar.order` so the reading order makes sense.
- **Scope:** don't touch pages outside the topic I give, except to fix links to pages you renamed or deleted.

## Workflow

1. **Plan first:**
   - Read my notes (and `archive/` if relevant), the existing pages for the topic, and the reference pages above.
   - Propose the page list (slug, order, deep or high-level, sources), what merges, and what gets removed or redirected.
   - Ask only if a choice is genuinely mine to make.
2. **Build:** one page at a time, then update the registry, links and redirects.
3. **Verify** before reporting:
   - `npx astro check` and `npx astro build`: 0 errors.
   - `node scripts/check-concepts.mjs`: no new errors (56 errors already exist on unrelated pages).
   - Run every Run-it snippet locally; each must print its stored answer.
   - Start the dev server with `astro dev --background`.
   - For each page, run `node scripts/qa/learn-check.mjs <outDir> <path>`. In Git Bash, prefix it with `MSYS_NO_PATHCONV=1`.
   - Extend `scripts/qa/variants-check.mjs` if you add drills, a hub or redirects.
   - Look at a screenshot of each page.
4. **Report** briefly: what was built, what was fixed from my notes, the coverage status, check results, and anything I should decide.
5. **Don't commit unless I ask.** When I ask: commit only the site work, **never commit new or untracked files in `inbox/`** (deletions in `inbox/` may be committed), and push to the `learning` branch.

---

**Topic(s):**
**Notes:**
**Depth / notes on scope:**
