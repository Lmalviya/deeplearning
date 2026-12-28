// @ts-check
/**
 * Wiki-style concept auto-linking.
 *
 *  - The first mention of a concept alias in each H2 section (and in each tab
 *    of an <Tabs> block) becomes a link to the concept page.
 *  - `[[NF4]]` or `[[NF4|the 4-bit format]]` always links (and fails the build if
 *    the target does not exist).
 *  - `<NoLink>…</NoLink>` prevents linking inside it.
 *  - Never links inside headings, code, inline code, math, existing links, or a
 *    page to itself. Terms listed under `missing:` in the registry get a dotted
 *    "No page yet" underline instead.
 */
import fs from 'node:fs';
import path from 'node:path';
import { loadRegistry, resolveMatch, resolveRef, WIKI_LINK, DOCS_DIR } from '../lib/concepts.mjs';

const SKIP = new Set([
	'heading',
	'code',
	'inlineCode',
	'math',
	'inlineMath',
	'link',
	'linkReference',
	'definition',
	'html',
	'mdxjsEsm',
	'mdxFlowExpression',
	'mdxTextExpression',
	'yaml',
]);
const SKIP_JSX = new Set(['NoLink', 'Mermaid', 'CodeRunner', 'a']);
const SECTION_JSX = new Set(['TabItem']);

/** @param {string | undefined} file */
function slugFromFile(file) {
	if (!file) return null;
	const rel = path.relative(DOCS_DIR, file).replace(/\\/g, '/');
	if (rel.startsWith('..')) return null;
	return rel.replace(/\.(mdx?|markdown)$/, '').replace(/\/index$/, '');
}

/** @param {string} url @param {string} id @param {string} text */
const linkNode = (url, id, text) => ({
	type: 'link',
	url,
	title: null,
	data: { hProperties: { className: ['concept-link'], 'data-concept': id, ...NEW_TAB } },
	children: [{ type: 'text', value: text }],
});

/** Links in note bodies open in a new tab so the page being read stays put. */
const NEW_TAB = { target: '_blank', rel: 'noopener' };

/** @param {any} node */
function openInNewTab(node) {
	const url = String(node.url ?? '');
	if (!/^(\/|https?:)/.test(url)) return; // keep #anchors and relative links in-page
	node.data ??= {};
	node.data.hProperties = { ...(node.data.hProperties ?? {}), ...NEW_TAB };
}

/** `format: learn` pages link a concept only on its first mention in the page. */
function isLearnFormat(/** @type {string | undefined} */ file) {
	if (!file) return false;
	try {
		const head = fs.readFileSync(file, 'utf8').split(/^---\s*$/m)[1] ?? '';
		return /^format:\s*['"]?learn\b/m.test(head);
	} catch {
		return false;
	}
}

/** `concept_links: false` turns auto-linking off for a page; [[wiki]] and Markdown links still work. */
function autoLinksOff(/** @type {string | undefined} */ file) {
	if (!file) return false;
	try {
		const head = fs.readFileSync(file, 'utf8').split(/^---\s*$/m)[1] ?? '';
		return /^concept_links:\s*false\b/m.test(head);
	} catch {
		return false;
	}
}

/** @param {string} term @param {string} text */
const missingNode = (term, text) => ({
	type: 'conceptMissing',
	data: {
		hName: 'span',
		hProperties: { className: ['concept-missing'], title: 'No page yet', 'data-missing': term, tabIndex: 0 },
	},
	children: [{ type: 'text', value: text }],
});

export default function remarkConceptLinks() {
	return (/** @type {any} */ tree, /** @type {any} */ file) => {
		const filePath = file?.path ?? file?.history?.[0];
		const slug = slugFromFile(filePath);
		if (!slug) return;
		const oncePerPage = isLearnFormat(filePath);
		const noAuto = autoLinksOff(filePath);
		const reg = loadRegistry();
		const self = reg.byPath.get(slug)?.id;
		const urlFor = (/** @type {string} */ p) => '/' + p.replace(/^\/|\/$/g, '') + '/';

		/** @type {Set<string>} */
		let seen = new Set();
		/** @type {string[]} */
		const broken = [];

		/** @param {string} value @returns {any[] | null} */
		function transform(value) {
			/** @type {any[]} */
			const out = [];
			let changed = false;
			let last = 0;
			// Pass 1: forced [[wiki]] links. Pass 2 (auto-linking) runs on the gaps.
			const pieces = [];
			for (const m of value.matchAll(WIKI_LINK)) {
				pieces.push({ start: m.index ?? 0, end: (m.index ?? 0) + m[0].length, ref: m[1], label: m[2] });
			}
			for (const p of pieces) {
				out.push(...autoLink(value.slice(last, p.start)));
				const c = resolveRef(reg, p.ref);
				if (c) out.push(linkNode(urlFor(c.path), c.id, (p.label ?? p.ref).trim()));
				else {
					broken.push(p.ref);
					out.push({ type: 'text', value: (p.label ?? p.ref).trim() });
				}
				last = p.end;
				changed = true;
			}
			const tail = autoLink(value.slice(last));
			out.push(...tail);
			if (tail.length !== 1 || tail[0].type !== 'text') changed = true;
			return changed ? out.filter((n) => n.type !== 'text' || n.value !== '') : null;
		}

		/** @param {string} text @returns {any[]} */
		function autoLink(text) {
			if (noAuto || !reg.regex || !text) return [{ type: 'text', value: text }];
			/** @type {any[]} */
			const out = [];
			let last = 0;
			for (const m of text.matchAll(reg.regex)) {
				const word = m[1];
				const e = resolveMatch(reg, word);
				if (!e) continue;
				const key = `${e.kind}:${e.id}`;
				if (seen.has(key)) continue;
				if (e.kind === 'concept' && e.id === self) continue;
				seen.add(key);
				const start = m.index ?? 0;
				const full = m[0];
				out.push({ type: 'text', value: text.slice(last, start) });
				if (e.kind === 'concept') {
					const c = reg.byId.get(e.id);
					if (c) out.push(linkNode(urlFor(c.path), c.id, full));
				} else out.push(missingNode(e.id, full));
				last = start + full.length;
			}
			out.push({ type: 'text', value: text.slice(last) });
			return out;
		}

		/** @param {any} node */
		function walk(node) {
			if (!node || !Array.isArray(node.children)) return;
			for (let i = 0; i < node.children.length; i++) {
				const child = node.children[i];
				if (child.type === 'heading' && child.depth <= 2 && !oncePerPage) seen = new Set();
				if (child.type === 'link') openInNewTab(child);
				if (SKIP.has(child.type)) continue;
				const isJsx = child.type === 'mdxJsxFlowElement' || child.type === 'mdxJsxTextElement';
				if (isJsx && SKIP_JSX.has(child.name)) continue;
				if (isJsx && SECTION_JSX.has(child.name) && !oncePerPage) {
					const saved = seen;
					seen = new Set();
					walk(child);
					seen = saved;
					continue;
				}
				if (child.type === 'text') {
					const repl = transform(child.value);
					if (repl) {
						node.children.splice(i, 1, ...repl);
						i += repl.length - 1;
					}
					continue;
				}
				walk(child);
			}
		}
		walk(tree);

		if (broken.length) {
			throw new Error(
				`[concept-links] ${slug}: broken [[link]] target(s): ${[...new Set(broken)].join(', ')}. ` +
					'Add the concept to src/data/concepts.yaml or fix the reference.',
			);
		}
	};
}
