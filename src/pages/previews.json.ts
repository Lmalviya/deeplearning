import type { APIRoute } from 'astro';
import { getKnowledgeIndex } from '../data/notes';
import { inlineMarkup } from '../lib/inline-markup';

/** Hover-preview data for every note, keyed by URL. Fetched lazily on first hover. */
export const GET: APIRoute = async () => {
	const { notes } = await getKnowledgeIndex();
	const data = Object.fromEntries(
		notes.map((n) => [
			n.url,
			{
				title: n.title,
				description: n.description,
				level: n.level,
				area: n.areaLabel + (n.topicLabel ? ' › ' + n.topicLabel : ''),
				tldr: n.tldr.slice(0, 2).map((t) => inlineMarkup(t)),
			},
		]),
	);
	return new Response(JSON.stringify(data), { headers: { 'Content-Type': 'application/json' } });
};
