// @ts-check
/**
 * Concept registry (src/data/concepts.yaml) + alias matcher.
 *
 * Shared by:
 *   - src/plugins/remark-concept-links.mjs  (turns mentions into links at render time)
 *   - src/data/notes.ts                     (backlinks, graph edges, Missing Concepts counts)
 *   - scripts/check-concepts.mjs            (build gate: broken / ambiguous aliases)
 *
 * Matching rules
 *   - whole word, longest alias first (so "QLoRA" is never read as "LoRA")
 *   - case-insensitive, except short all-caps acronyms (≤ 5 chars, e.g. "KV", "PPO"),
 *     which must match exactly so ordinary words are not linked by accident
 *   - a trailing plural "s" is allowed ("adapters" → adapter)
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import YAML from 'yaml';

const here = path.dirname(fileURLToPath(import.meta.url));
export const REGISTRY_PATH = path.resolve(here, '../data/concepts.yaml');
export const DOCS_DIR = path.resolve(here, '../content/docs');

/**
 * @typedef {{ id: string, title: string, path: string, definition: string, level?: string, aliases: string[] }} Concept
 * @typedef {{ term: string, aliases?: string[], note?: string }} MissingTerm
 * @typedef {{ alias: string, kind: 'concept' | 'missing', id: string, caseSensitive: boolean }} AliasEntry
 * @typedef {{ concepts: Concept[], missing: MissingTerm[], byId: Map<string, Concept>, byPath: Map<string, Concept>,
 *   aliasMap: Map<string, AliasEntry[]>, regex: RegExp | null, ambiguous: { alias: string, ids: string[] }[] }} Registry
 */

const ACRONYM = /^[A-Z0-9³²\-.]{2,5}$/;
const escapeRe = (/** @type {string} */ s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

/** @type {{ mtime: number, reg: Registry } | null} */
let cache = null;

/** Load and index the registry. Re-reads the file when it changes (dev server). */
export function loadRegistry(file = REGISTRY_PATH) {
	const mtime = fs.existsSync(file) ? fs.statSync(file).mtimeMs : 0;
	if (cache && cache.mtime === mtime) return cache.reg;
	const raw = mtime ? YAML.parse(fs.readFileSync(file, 'utf8')) ?? {} : {};
	/** @type {Concept[]} */
	const concepts = (raw.concepts ?? []).map((/** @type {any} */ c) => ({
		...c,
		aliases: [...new Set([c.title, ...(c.aliases ?? [])].filter(Boolean))],
	}));
	/** @type {MissingTerm[]} */
	const missing = (raw.missing ?? []).map((/** @type {any} */ m) => ({ ...m, aliases: [...new Set([m.term, ...(m.aliases ?? [])])] }));

	/** @type {Map<string, AliasEntry[]>} */
	const aliasMap = new Map();
	const push = (/** @type {AliasEntry} */ e) => {
		const k = e.alias.toLowerCase();
		const list = aliasMap.get(k) ?? [];
		if (!list.some((x) => x.id === e.id && x.kind === e.kind)) list.push(e);
		aliasMap.set(k, list);
	};
	for (const c of concepts)
		for (const a of c.aliases) push({ alias: a, kind: 'concept', id: c.id, caseSensitive: ACRONYM.test(a) });
	for (const m of missing)
		for (const a of m.aliases ?? []) push({ alias: a, kind: 'missing', id: m.term, caseSensitive: ACRONYM.test(a) });

	const ambiguous = [...aliasMap.entries()]
		.filter(([, list]) => new Set(list.map((e) => e.kind + ':' + e.id)).size > 1)
		.map(([alias, list]) => ({ alias, ids: list.map((e) => `${e.kind}:${e.id}`) }));

	const aliases = [...aliasMap.values()].map((l) => l[0].alias).sort((a, b) => b.length - a.length);
	const regex = aliases.length
		? new RegExp(`(?<![\\p{L}\\p{N}_])(${aliases.map(escapeRe).join('|')})(s?)(?![\\p{L}\\p{N}_])`, 'giu')
		: null;

	/** @type {Registry} */
	const reg = {
		concepts,
		missing,
		byId: new Map(concepts.map((c) => [c.id, c])),
		byPath: new Map(concepts.map((c) => [c.path, c])),
		aliasMap,
		regex,
		ambiguous,
	};
	cache = { mtime, reg };
	return reg;
}

/**
 * Resolve one regex match to a registry entry, applying the case rule.
 * Concepts win over missing terms when an alias is shared.
 * @param {Registry} reg @param {string} text
 * @returns {AliasEntry | null}
 */
export function resolveMatch(reg, text) {
	const list = reg.aliasMap.get(text.toLowerCase());
	if (!list) return null;
	const ok = list.filter((e) => !e.caseSensitive || e.alias === text);
	return ok.find((e) => e.kind === 'concept') ?? ok[0] ?? null;
}

/** Resolve a [[target]] reference: id, title or any alias. */
export function resolveRef(/** @type {Registry} */ reg, /** @type {string} */ ref) {
	const key = ref.trim();
	return reg.byId.get(key) ?? reg.concepts.find((c) => c.aliases.some((a) => a.toLowerCase() === key.toLowerCase())) ?? null;
}

export const WIKI_LINK = /\[\[([^\]|]+?)(?:\|([^\]]+?))?\]\]/g;

/**
 * Strip an MDX body down to linkable prose, split into H2 sections.
 * Used for build-time counting (backlinks, Missing Concepts); the remark plugin
 * works on the real syntax tree instead.
 * @param {string} body
 */
export function proseSections(body) {
	const cleaned = body
		.replace(/^import .*$/gm, '')
		.replace(/^export .*$/gm, '')
		.replace(/```[\s\S]*?```/g, ' ')
		.replace(/\$\$[\s\S]*?\$\$/g, ' ')
		.replace(/<NoLink>[\s\S]*?<\/NoLink>/g, ' ')
		.replace(/<(Mermaid|CodeRunner|Calculator|FunctionPlot|Stepper|DecisionTree|MaskGrid|QuantViz|VectorPlay|LowRank|StepAnimation|AttentionHeatmap|SoftmaxTemperature|SoftLookup|Exercise|Flashcards|DecodingViz)\b[\s\S]*?\/>/g, ' ')
		.replace(/<\/?[A-Za-z][^<>]*?>/g, ' ');
	const sections = cleaned.split(/^##\s+.*$/m);
	return sections.map((s) =>
		s
			.split('\n')
			.filter((l) => !/^#{1,6}\s/.test(l))
			.join('\n')
			.replace(/`[^`\n]*`/g, ' ')
			.replace(/\$[^$\n]*\$/g, ' ')
			.replace(/\[([^\]]*)\]\([^)]*\)/g, ' '),
	);
}

/**
 * Concept and missing-term mentions in a body (first mention per H2 section,
 * plus every forced [[link]]). Returns counts keyed by "concept:<id>" / "missing:<term>".
 * @param {Registry} reg @param {string} body @param {string | undefined} selfId
 */
export function scanMentions(reg, body, selfId) {
	/** @type {Map<string, number>} */
	const counts = new Map();
	/** @type {string[]} */
	const broken = [];
	const bump = (/** @type {string} */ k) => counts.set(k, (counts.get(k) ?? 0) + 1);
	for (const section of proseSections(body)) {
		const seen = new Set();
		const withoutWiki = section.replace(WIKI_LINK, (_m, ref) => {
			const c = resolveRef(reg, ref);
			if (c) {
				if (c.id !== selfId) bump('concept:' + c.id);
			} else broken.push(ref);
			return ' ';
		});
		if (!reg.regex) continue;
		for (const m of withoutWiki.matchAll(reg.regex)) {
			const e = resolveMatch(reg, m[1]);
			if (!e) continue;
			const k = `${e.kind}:${e.id}`;
			if (seen.has(k) || (e.kind === 'concept' && e.id === selfId)) continue;
			seen.add(k);
			bump(k);
		}
	}
	return { counts, broken };
}
