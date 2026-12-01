/**
 * Build-time knowledge index. Everything here runs during `astro build`
 * (or on the dev server) and is serialised into the static HTML; nothing
 * ships a backend. Components import `getKnowledgeIndex()` and pass the
 * plain-object results to islands as props.
 */
import { getCollection, type CollectionEntry } from 'astro:content';

export type EdgeKind = 'prerequisite' | 'related' | 'link';

export interface NoteMeta {
	slug: string;
	url: string;
	title: string;
	description: string;
	category: string;
	tags: string[];
	level: 'beginner' | 'intermediate' | 'advanced' | null;
	prerequisites: string[];
	related: string[];
	/** Other notes linked from the body with Markdown links. */
	bodyLinks: string[];
	created: string | null;
	lastReviewed: string | null;
	reviewIntervalDays: number;
	readingMinutes: number;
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

export interface KnowledgeIndex {
	notes: NoteMeta[];
	bySlug: Map<string, NoteMeta>;
	edges: GraphEdge[];
	backlinks: Map<string, Backlink[]>;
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
	for (const m of body.matchAll(/\]\((\/[^)\s]+)\)/g)) out.add(normaliseSlug(m[1]));
	return [...out].filter(Boolean);
}

function toISODate(d: Date | undefined): string | null {
	return d ? d.toISOString().slice(0, 10) : null;
}

export function isNote(entry: CollectionEntry<'docs'>): boolean {
	return Boolean(entry.data.created) && entry.id.includes('/');
}

function toMeta(entry: CollectionEntry<'docs'>): NoteMeta {
	const d = entry.data;
	const category = entry.id.split('/')[0];
	return {
		slug: entry.id,
		url: noteUrl(entry.id),
		title: d.title,
		description: d.description ?? '',
		category,
		tags: d.tags,
		level: d.level ?? null,
		prerequisites: d.prerequisites,
		related: d.related,
		bodyLinks: extractBodyLinks(entry.body ?? ''),
		created: toISODate(d.created),
		lastReviewed: toISODate(d.last_reviewed),
		reviewIntervalDays: d.review_interval_days,
		readingMinutes: readingMinutes(entry.body ?? ''),
	};
}

let cached: Promise<KnowledgeIndex> | undefined;

export function getKnowledgeIndex(): Promise<KnowledgeIndex> {
	cached ??= build();
	return cached;
}

async function build(): Promise<KnowledgeIndex> {
	const entries = await getCollection('docs', isNote);
	const notes = entries.map(toMeta).sort((a, b) => a.title.localeCompare(b.title));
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

	return { notes, bySlug, edges, backlinks };
}

/** Compact shape handed to client islands (keeps HTML payload small). */
export interface NoteSummary {
	slug: string;
	url: string;
	title: string;
	description: string;
	category: string;
	tags: string[];
	level: NoteMeta['level'];
	created: string | null;
	lastReviewed: string | null;
	reviewIntervalDays: number;
}

export function summarise(n: NoteMeta): NoteSummary {
	const { slug, url, title, description, category, tags, level, created, lastReviewed, reviewIntervalDays } = n;
	return { slug, url, title, description, category, tags, level, created, lastReviewed, reviewIntervalDays };
}

export function humanCategory(category: string): string {
	return category.replace(/-/g, ' ').replace(/^\w/, (c) => c.toUpperCase());
}
