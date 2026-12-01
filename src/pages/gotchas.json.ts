import type { APIRoute } from 'astro';
import { getKnowledgeIndex } from '../data/notes';

/** All gotchas, corrections, conflicts, updates, open questions and incident root causes. */
export const GET: APIRoute = async () => {
	const { gotchas } = await getKnowledgeIndex();
	return new Response(JSON.stringify(gotchas), { headers: { 'Content-Type': 'application/json' } });
};
