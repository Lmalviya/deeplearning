import type { APIRoute } from 'astro';
import { getKnowledgeIndex } from '../data/notes';
import { blockMarkup } from '../lib/inline-markup';

/** Every practice item on the site, for /revise sessions. */
export const GET: APIRoute = async () => {
	const { practice } = await getKnowledgeIndex();
	const items = practice.map((p) => ({
		id: p.id,
		slug: p.slug,
		url: p.url,
		title: p.title,
		area: p.area,
		areaLabel: p.areaLabel,
		topic: p.topic,
		kind: p.kind,
		promptHtml: blockMarkup(p.prompt),
		answerHtml: blockMarkup(p.answer),
	}));
	return new Response(JSON.stringify(items), { headers: { 'Content-Type': 'application/json' } });
};
