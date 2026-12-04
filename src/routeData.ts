import { defineRouteMiddleware } from '@astrojs/starlight/route-data';

/**
 * Concept pages get Connections, Practice and Sources appended automatically
 * (see components/PageExtras.astro). Add them to the table of contents too.
 */
export const onRequest = defineRouteMiddleware((context) => {
	const route = context.locals.starlightRoute;
	const data = route.entry.data as {
		created?: Date;
		format?: string;
		recall?: unknown;
		practice?: unknown;
		qna_hub_slugs?: string[];
		sources?: string[];
		references?: { url?: string }[];
	};
	if (!data.created || !route.toc) return;
	const learn = data.format === 'learn';
	const extra = learn
		? data.recall
			? [{ depth: 2, slug: 'test-yourself', text: 'Test yourself', children: [] }]
			: []
		: [{ depth: 2, slug: 'connections', text: 'Connections', children: [] }];
	if (data.practice && !data.qna_hub_slugs?.length) extra.push({ depth: 2, slug: 'practice', text: 'Practice', children: [] });
	const refs = learn ? (data.references ?? []).filter((r) => /^https?:/.test(r.url ?? '')).length : data.references?.length ?? 0;
	const srcs = learn ? 0 : data.sources?.length ?? 0;
	if (srcs + refs > 0) extra.push({ depth: 2, slug: 'sources', text: learn ? 'Resources' : 'Sources', children: [] });
	route.toc.items.push(...extra);
});
