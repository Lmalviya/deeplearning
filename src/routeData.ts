import { defineRouteMiddleware } from '@astrojs/starlight/route-data';

/**
 * Concept pages get Connections, Practice and Sources appended automatically
 * (see components/PageExtras.astro). Add them to the table of contents too.
 */
export const onRequest = defineRouteMiddleware((context) => {
	const route = context.locals.starlightRoute;
	const data = route.entry.data as { created?: Date; practice?: unknown; sources?: string[]; references?: unknown[] };
	if (!data.created || !route.toc) return;
	const extra = [{ depth: 2, slug: 'connections', text: 'Connections', children: [] }];
	if (data.practice) extra.push({ depth: 2, slug: 'practice', text: 'Practice', children: [] });
	if ((data.sources?.length ?? 0) + (data.references?.length ?? 0) > 0) extra.push({ depth: 2, slug: 'sources', text: 'Sources', children: [] });
	route.toc.items.push(...extra);
});
