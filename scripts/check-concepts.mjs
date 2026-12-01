#!/usr/bin/env node
// @ts-check
/**
 * Build gate for the knowledge base. Runs before `astro build` (see package.json).
 *
 * Fails (exit 1) on:
 *   - a registry entry whose page file does not exist
 *   - a [[wiki link]] that resolves to no concept
 *   - a prerequisites/related slug or root-relative Markdown link to a page that does not exist
 * Warns on:
 *   - ambiguous aliases (one alias used by two concepts / missing terms)
 *   - concept pages that are not in the registry
 *   - registry titles that differ from the page title
 */
import fs from 'node:fs';
import path from 'node:path';
import YAML from 'yaml';
import { loadRegistry, scanMentions, DOCS_DIR } from '../src/lib/concepts.mjs';
import { AREAS } from '../src/data/areas.mjs';

const reg = loadRegistry();
// --pending: while pages are still being written, references to pages that do not
// exist yet are warnings instead of errors. `npm run build` never passes it.
const PENDING = process.argv.includes('--pending');
const errors = [];
const warnings = [];

/** @param {string} dir @returns {string[]} */
function walk(dir) {
	return fs.readdirSync(dir, { withFileTypes: true }).flatMap((d) => {
		const p = path.join(dir, d.name);
		return d.isDirectory() ? walk(p) : /\.mdx?$/.test(d.name) ? [p] : [];
	});
}

const files = walk(DOCS_DIR);
const pages = new Map();
for (const f of files) {
	const slug = path.relative(DOCS_DIR, f).replace(/\\/g, '/').replace(/\.mdx?$/, '').replace(/(^|\/)index$/, '');
	const src = fs.readFileSync(f, 'utf8');
	const m = src.match(/^---\r?\n([\s\S]*?)\r?\n---/);
	let data = {};
	try {
		data = m ? YAML.parse(m[1]) ?? {} : {};
	} catch (e) {
		errors.push(`${slug}: invalid frontmatter YAML (${/** @type {Error} */ (e).message.split('\n')[0]})`);
	}
	pages.set(slug, { file: f, src, body: m ? src.slice(m[0].length) : src, data });
	// Lint: string lists (tldr, quick_gotchas, tags…) must be strings, not accidental mappings.
	for (const key of ['tldr', 'quick_gotchas', 'tags', 'sources', 'prerequisites', 'related'])
		for (const [i, v] of (/** @type {any} */ (data)[key] ?? []).entries())
			if (typeof v !== 'string')
				errors.push(`${slug}: ${key}[${i}] is not a string. Quote list items that contain ": " (got ${JSON.stringify(v).slice(0, 80)})`);
}
const areaIds = new Set(AREAS.map((a) => a.id));
const isConceptPage = (/** @type {string} */ slug) => areaIds.has(slug.split('/')[0]) && slug.split('/').length === 3;

// Registry → files
for (const c of reg.concepts) {
	if (!c.id || !c.path || !c.title) errors.push(`registry: entry ${JSON.stringify(c.id ?? c.title)} needs id, title and path`);
	const page = pages.get(c.path);
	if (!page) errors.push(`registry: "${c.id}" points to missing page ${c.path}`);
	else if (page.data.title && page.data.title !== c.title)
		warnings.push(`registry: "${c.id}" title "${c.title}" differs from page title "${page.data.title}"`);
	const { area, topic } = (() => {
		const [a, t] = c.path.split('/');
		const ar = AREAS.find((x) => x.id === a);
		return { area: ar, topic: ar?.topics.find((x) => x.id === t) };
	})();
	if (!area || !topic) errors.push(`registry: "${c.id}" path ${c.path} is not under a known area/topic (src/data/areas.mjs)`);
}
const ids = reg.concepts.map((c) => c.id);
for (const id of new Set(ids.filter((x, i) => ids.indexOf(x) !== i))) errors.push(`registry: duplicate id "${id}"`);

// Pages → registry
for (const slug of pages.keys())
	if (isConceptPage(slug) && !reg.byPath.has(slug)) warnings.push(`page ${slug} has no registry entry (it will not be auto-linked)`);

for (const a of reg.ambiguous) warnings.push(`ambiguous alias "${a.alias}" → ${a.ids.join(', ')}`);

// Links
let linkCount = 0;
for (const [slug, page] of pages) {
	const self = reg.byPath.get(slug)?.id;
	const { counts, broken } = scanMentions(reg, page.body, self);
	linkCount += [...counts.keys()].filter((k) => k.startsWith('concept:')).length;
	for (const b of broken) errors.push(`${slug}: broken [[${b}]]`);
	for (const key of ['prerequisites', 'related'])
		for (const t of /** @type {any} */ (page.data)[key] ?? [])
			if (!pages.has(String(t).replace(/^\/|\/$/g, '')))
				(PENDING ? warnings : errors).push(`${slug}: ${key} → missing page "${t}"`);
	const body = page.body.replace(/```[\s\S]*?```/g, '');
	for (const m of body.matchAll(/\]\((\/[^)\s#?]*)[^)]*\)/g)) {
		const target = m[1].replace(/^\/|\/$/g, '');
		if (target && !pages.has(target) && !/\.(png|svg|jpg|webp|json|py)$/.test(target))
			(PENDING ? warnings : errors).push(`${slug}: link to missing page /${target}/`);
	}
}

for (const w of warnings) console.warn(`  ⚠ ${w}`);
for (const e of errors) console.error(`  ✗ ${e}`);
console.log(
	`concepts: ${reg.concepts.length} registered, ${reg.missing.length} missing terms, ${linkCount} concept links checked, ` +
		`${warnings.length} warning(s), ${errors.length} error(s)`,
);
if (errors.length) process.exit(1);
