/**
 * Build-time knowledge index. Everything here runs during `astro build`
 * (or on the dev server) and is serialised into the static HTML; nothing
 * ships a backend. Components import `getKnowledgeIndex()` and pass the
 * plain-object results to islands as props.
 */
import { getCollection, type CollectionEntry } from 'astro:content';
import { loadRegistry, scanMentions } from '../lib/concepts.mjs';
import { inlineMarkup } from '../lib/inline-markup';
import { AREAS, locate } from './areas.mjs';

export type EdgeKind = 'prerequisite' | 'related' | 'link' | 'mention';

export interface NoteMeta {
	slug: string;
	url: string;
	title: string;
	description: string;
	/** Area id (first path segment), e.g. "fine-tuning". */
	category: string;
	area: string;
	areaLabel: string;
	topic: string;
	topicLabel: string;
	tags: string[];
	level: 'beginner' | 'intermediate' | 'advanced' | null;
	prerequisites: string[];
	related: string[];
	/** Other notes linked from the body with Markdown links. */
	bodyLinks: string[];
	/** Concepts mentioned in the body (auto-links and [[links]]). */
	mentions: string[];
	created: string | null;
	lastReviewed: string | null;
	reviewIntervalDays: number;
	readingMinutes: number;
	tldr: string[];
	stub: boolean;
	order: number;
	format: 'classic' | 'learn';
}

export interface GraphEdge {
	source: string;
	target: string;
	kind: EdgeKind;
}

export interface Backlink {
	note: NoteMeta;
	kinds: EdgeKind[];
}

export type PracticeKind = 'recall' | 'grill' | 'breakit' | 'runit' | 'explain';

/** One reviewable item, flattened for /revise. */
export interface PracticeItem {
	id: string;
	slug: string;
	url: string;
	title: string;
	area: string;
	areaLabel: string;
	topic: string;
	kind: PracticeKind;
	prompt: string;
	answer: string;
	/** Question type (concept, why, compare, calculate, scenario, trap), if tagged. */
	qtype: string | null;
	/** 1 basic · 2 solid · 3 hard, if tagged. */
	level: number | null;
}

export type GotchaKind = 'gotcha' | 'corrected' | 'conflict' | 'updated' | 'verify' | 'incident';

export interface GotchaEntry {
	slug: string;
	url: string;
	page: string;
	area: string;
	areaLabel: string;
	kind: GotchaKind;
	title: string;
	html: string;
	text: string;
	source: string | null;
}

export interface MissingEntry {
	term: string;
	note: string | null;
	count: number;
	pages: { slug: string; url: string; title: string }[];
}

export interface KnowledgeIndex {
	notes: NoteMeta[];
	bySlug: Map<string, NoteMeta>;
	edges: GraphEdge[];
	backlinks: Map<string, Backlink[]>;
	practice: PracticeItem[];
	gotchas: GotchaEntry[];
	missing: MissingEntry[];
}

const BASE = import.meta.env.BASE_URL.replace(/\/?$/, '/');

/** Prefix a site-relative path with the configured base. */
export function withBase(path: string): string {
	return BASE + path.replace(/^\//, '');
}

export function noteUrl(slug: string): string {
	return withBase(slug.replace(/\/?$/, '/'));
}

const WORDS_PER_MINUTE = 230;

function readingMinutes(body: string): number {
	const prose = body
		.replace(/^import .*$/gm, '')
		.replace(/<[^>]+>/g, ' ')
		.replace(/\$\$[\s\S]*?\$\$/g, ' ');
	const words = prose.split(/\s+/).filter(Boolean).length;
	return Math.max(1, Math.round(words / WORDS_PER_MINUTE));
}

function normaliseSlug(raw: string): string {
	let s = raw.split('#')[0].split('?')[0];
	const baseNoSlash = BASE.replace(/\/$/, '');
	if (baseNoSlash && s.startsWith(baseNoSlash + '/')) s = s.slice(baseNoSlash.length);
	return s.replace(/^\/+|\/+$/g, '');
}

/** Root-relative Markdown links: [text](/deep-learning/softmax/#section) */
function extractBodyLinks(body: string): string[] {
	const out = new Set<string>();
	for (const m of body.replace(/```[\s\S]*?```/g, '').matchAll(/\]\((\/[^)\s]+)\)/g)) out.add(normaliseSlug(m[1]));
	return [...out].filter(Boolean);
}

function toISODate(d: Date | undefined): string | null {
	return d ? d.toISOString().slice(0, 10) : null;
}

export function isNote(entry: CollectionEntry<'docs'>): boolean {
	return Boolean(entry.data.created) && entry.id.includes('/');
}

/** Small stable hash so practice-item ids survive reordering. */
function hash(s: string): string {
	let h = 0x811c9dc5;
	for (let i = 0; i < s.length; i++) {
		h ^= s.charCodeAt(i);
		h = Math.imul(h, 0x01000193);
	}
	return (h >>> 0).toString(36);
}

function toMeta(entry: CollectionEntry<'docs'>, mentions: string[]): NoteMeta {
	const d = entry.data;
	const { area, topic } = locate(entry.id);
	const category = entry.id.split('/')[0];
	return {
		slug: entry.id,
		url: noteUrl(entry.id),
		title: d.title,
		description: d.description ?? '',
		category,
		area: area?.id ?? category,
		areaLabel: area?.label ?? humanCategory(category),
		topic: topic?.id ?? '',
		topicLabel: topic?.label ?? '',
		tags: d.tags,
		level: d.level ?? null,
		prerequisites: d.prerequisites,
		related: d.related,
		bodyLinks: extractBodyLinks(entry.body ?? ''),
		mentions,
		created: toISODate(d.created),
		lastReviewed: toISODate(d.last_reviewed),
		reviewIntervalDays: d.review_interval_days,
		readingMinutes: readingMinutes(entry.body ?? ''),
		tldr: d.tldr,
		stub: d.stub,
		order: (d.sidebar as { order?: number } | undefined)?.order ?? 999,
		format: d.format,
	};
}

const CALLOUT = /<Callout\b([^>]*)>([\s\S]*?)<\/Callout>/g;
const ATTR = /(\w+)=(?:"([^"]*)"|'([^']*)')/g;
const LOGGED = new Set(['gotcha', 'corrected', 'conflict', 'updated', 'verify']);

function plain(md: string): string {
	return md
		.replace(/\$\$([\s\S]*?)\$\$/g, '$$$1$$')
		.replace(/\[\[([^\]|]+)(?:\|([^\]]+))?\]\]/g, (_m, a, b) => b ?? a)
		.replace(/\[([^\]]+)\]\([^)]+\)/g, '$1')
		.replace(/<\/?[A-Za-z][^>]*>/g, '')
		.replace(/\n{2,}/g, '\n')
		.trim();
}

function extractGotchas(entry: CollectionEntry<'docs'>, meta: NoteMeta): GotchaEntry[] {
	const out: GotchaEntry[] = [];
	const body = entry.body ?? '';
	for (const m of body.matchAll(CALLOUT)) {
		const attrs: Record<string, string> = {};
		for (const a of m[1].matchAll(ATTR)) attrs[a[1]] = a[2] ?? a[3];
		const kind = attrs.variant;
		if (!LOGGED.has(kind)) continue;
		const text = plain(m[2]);
		out.push({
			slug: meta.slug,
			url: meta.url,
			page: meta.title,
			area: meta.area,
			areaLabel: meta.areaLabel,
			kind: kind as GotchaKind,
			title: attrs.title ?? '',
			html: text
				.split('\n')
				.map((p) => `<p>${inlineMarkup(p)}</p>`)
				.join(''),
			text: `${attrs.title ?? ''} ${text}`.toLowerCase(),
			source: attrs.source ?? null,
		});
	}
	for (const b of entry.data.practice?.breakit ?? []) {
		const rc = b.root_cause ?? b.postmortem;
		out.push({
			slug: meta.slug,
			url: meta.url,
			page: meta.title,
			area: meta.area,
			areaLabel: meta.areaLabel,
			kind: 'incident',
			title: b.title,
			html: `<p><strong>Symptoms:</strong> ${inlineMarkup(b.symptoms)}</p><p><strong>Root cause:</strong> ${inlineMarkup(rc)}</p>`,
			text: `${b.title} ${b.symptoms} ${rc}`.toLowerCase(),
			source: null,
		});
	}
	return out;
}

function extractPractice(entry: CollectionEntry<'docs'>, meta: NoteMeta): PracticeItem[] {
	const p = entry.data.practice;
	if (!p) return [];
	const base = { slug: meta.slug, url: meta.url, title: meta.title, area: meta.area, areaLabel: meta.areaLabel, topic: meta.topic };
	const mk = (kind: PracticeKind, prompt: string, answer: string, qtype: string | null = null, level: number | null = null): PracticeItem => ({
		...base,
		id: `${meta.slug}#${kind}-${hash(prompt)}`,
		kind,
		prompt,
		answer,
		qtype,
		level,
	});
	return [
		...p.recall.map((x) => mk('recall', x.q, x.a, x.type ?? null, x.level ?? null)),
		...p.grill.map((x) => mk('grill', x.q, x.a, x.type ?? null, x.level ?? null)),
		...p.breakit.map((x) => mk('breakit', `**${x.title}.** ${x.symptoms} What is your diagnosis?`, x.postmortem)),
		...p.runit.map((x) =>
			mk('runit', `${x.prompt} (predict, then check on the page)`, `${x.answer}${x.unit ? ' ' + x.unit : ''}${x.explain ? '. ' + x.explain : ''}`),
		),
		...(p.explain ? [mk('explain', p.explain.prompt ?? `Explain ${meta.title} out loud in two minutes.`, p.explain.script)] : []),
	];
}

let cached: Promise<KnowledgeIndex> | undefined;

export function getKnowledgeIndex(): Promise<KnowledgeIndex> {
	cached ??= build();
	return cached;
}

async function build(): Promise<KnowledgeIndex> {
	const reg = loadRegistry();
	const entries = await getCollection('docs', isNote);
	const missingCounts = new Map<string, Map<string, number>>();

	const pairs = entries.map((entry) => {
		const self = reg.byPath.get(entry.id)?.id;
		const { counts } = scanMentions(reg, entry.body ?? '', self);
		const mentions: string[] = [];
		for (const [k, n] of counts) {
			const [kind, id] = [k.slice(0, k.indexOf(':')), k.slice(k.indexOf(':') + 1)];
			if (kind === 'concept') {
				const c = reg.byId.get(id);
				if (c) mentions.push(c.path);
			} else {
				const per = missingCounts.get(id) ?? new Map<string, number>();
				per.set(entry.id, (per.get(entry.id) ?? 0) + n);
				missingCounts.set(id, per);
			}
		}
		return { entry, meta: toMeta(entry, mentions) };
	});

	const areaOrder = new Map(AREAS.map((a, i) => [a.id, i]));
	const notes = pairs
		.map((p) => p.meta)
		.sort((a, b) => a.title.localeCompare(b.title));
	const bySlug = new Map(notes.map((n) => [n.slug, n]));

	const edgeKey = new Map<string, GraphEdge>();
	const add = (source: string, target: string, kind: EdgeKind) => {
		if (source === target || !bySlug.has(target)) return;
		const key = `${source}→${target}→${kind}`;
		if (!edgeKey.has(key)) edgeKey.set(key, { source, target, kind });
	};
	for (const n of notes) {
		n.prerequisites.forEach((t) => add(n.slug, t, 'prerequisite'));
		n.related.forEach((t) => add(n.slug, t, 'related'));
		n.bodyLinks.forEach((t) => add(n.slug, t, 'link'));
		n.mentions.forEach((t) => add(n.slug, t, 'mention'));
	}
	const edges = [...edgeKey.values()];

	// "Notes that link here": any incoming edge, grouped by source note.
	const backlinks = new Map<string, Backlink[]>();
	for (const e of edges) {
		const list = backlinks.get(e.target) ?? [];
		let item = list.find((b) => b.note.slug === e.source);
		if (!item) {
			item = { note: bySlug.get(e.source)!, kinds: [] };
			list.push(item);
		}
		if (!item.kinds.includes(e.kind)) item.kinds.push(e.kind);
		backlinks.set(e.target, list);
	}

	const ordered = [...pairs].sort(
		(a, b) =>
			(areaOrder.get(a.meta.area) ?? 99) - (areaOrder.get(b.meta.area) ?? 99) ||
			a.meta.topic.localeCompare(b.meta.topic) ||
			a.meta.order - b.meta.order,
	);
	const practice = ordered.flatMap((p) => extractPractice(p.entry, p.meta));
	const gotchas = ordered.flatMap((p) => extractGotchas(p.entry, p.meta));

	const missing: MissingEntry[] = reg.missing
		.map((m) => {
			const per = missingCounts.get(m.term) ?? new Map<string, number>();
			const pages = [...per.keys()].flatMap((s) => {
				const n = bySlug.get(s);
				return n ? [{ slug: n.slug, url: n.url, title: n.title }] : [];
			});
			return { term: m.term, note: m.note ?? null, count: [...per.values()].reduce((a, b) => a + b, 0), pages };
		})
		.sort((a, b) => b.count - a.count || a.term.localeCompare(b.term));

	return { notes, bySlug, edges, backlinks, practice, gotchas, missing };
}

/** Compact shape handed to client islands (keeps HTML payload small). */
export interface NoteSummary {
	slug: string;
	url: string;
	title: string;
	description: string;
	category: string;
	area: string;
	areaLabel: string;
	tags: string[];
	level: NoteMeta['level'];
	created: string | null;
	lastReviewed: string | null;
	reviewIntervalDays: number;
}

export function summarise(n: NoteMeta): NoteSummary {
	const { slug, url, title, description, category, area, areaLabel, tags, level, created, lastReviewed, reviewIntervalDays } = n;
	return { slug, url, title, description, category, area, areaLabel, tags, level, created, lastReviewed, reviewIntervalDays };
}

export function humanCategory(category: string): string {
	const area = AREAS.find((a) => a.id === category);
	return area?.label ?? category.replace(/-/g, ' ').replace(/^\w/, (c) => c.toUpperCase());
}
