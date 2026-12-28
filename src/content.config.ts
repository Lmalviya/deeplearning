import { defineCollection } from 'astro:content';
import { docsLoader, i18nLoader } from '@astrojs/starlight/loaders';
import { docsSchema, i18nSchema } from '@astrojs/starlight/schema';
import { z } from 'astro/zod';

import { ASPECTS } from './data/aspects';
const aspect = z.enum(ASPECTS);

/** Question types, so the Q&A page can filter (e.g. only "compare" questions). */
export const QUESTION_TYPES = ['concept', 'why', 'compare', 'calculate', 'scenario', 'trap'] as const;
const qa = z.object({
	q: z.string(),
	a: z.string(),
	type: z.enum(QUESTION_TYPES).optional(),
	/** 1 = basic, 2 = solid, 3 = hard follow-up. */
	level: z.union([z.literal(1), z.literal(2), z.literal(3)]).optional(),
});

const practice = z
	.object({
		/** Type an answer, reveal, then rate Got it / Shaky / Forgot. */
		recall: z.array(qa).default([]),
		/** Tough interview follow-ups. */
		grill: z.array(qa).default([]),
		/** Production incidents: symptoms → your diagnosis → postmortem. */
		breakit: z
			.array(z.object({ title: z.string(), symptoms: z.string(), postmortem: z.string(), root_cause: z.string().optional() }))
			.default([]),
		/** Predict a number, run the code, compare. The code's last printed number is the answer. */
		runit: z
			.array(
				z.object({
					prompt: z.string(),
					code: z.string(),
					answer: z.number(),
					tolerance: z.number().default(0.05),
					unit: z.string().optional(),
					explain: z.string().optional(),
				}),
			)
			.default([]),
		/** A two-minute spoken explanation. */
		explain: z.object({ prompt: z.string().optional(), script: z.string(), seconds: z.number().default(120) }).optional(),
	})
	.optional();

/** Extra frontmatter every knowledge-base note may carry. All optional so
 *  utility pages (home, revise, graph) don't have to fill them in. */
const noteFields = z.object({
	/** `learn`: relearn-first layout (no TL;DR / coverage / connections; Recall card at the end). */
	format: z.enum(['classic', 'learn']).default('classic'),
	/** Set to false to turn off automatic concept links (the page then has only hand-placed links). */
	concept_links: z.boolean().default(true),
	/** Recall card shown at the end of `learn` pages ("Test yourself"). */
	recall: z
		.object({
			/** The 30-second spoken answer. */
			answer: z.string(),
			/** Claim → because chains. */
			chains: z.array(z.object({ claim: z.string(), because: z.string() })).default([]),
			/** Numbers worth remembering. */
			numbers: z.array(z.object({ value: z.string(), meaning: z.string() })).default([]),
			/** Interview traps, one line each. */
			traps: z.array(z.string()).default([]),
			/** What to redraw from memory (the diagram itself lives on the page). */
			redraw: z.string().optional(),
		})
		.optional(),
	/** Q&A hub pages: which pages' practice items to gather. */
	qna_hub_slugs: z.array(z.string()).default([]),
	tags: z.array(z.string()).default([]),
	level: z.enum(['beginner', 'intermediate', 'advanced']).optional(),
	prerequisites: z.array(z.string()).default([]),
	related: z.array(z.string()).default([]),
	created: z.coerce.date().optional(),
	last_reviewed: z.coerce.date().optional(),
	review_interval_days: z.number().int().positive().default(7),
	tldr: z.array(z.string()).default([]),
	/** LaTeX strings shown with the TL;DR and kept in Quick Revise mode. */
	key_formulas: z
		.array(z.object({ label: z.string(), tex: z.string(), symbols: z.array(z.object({ s: z.string(), m: z.string() })).default([]) }))
		.default([]),
	/** Short list of the gotchas, shown in Quick Revise (the full ones live in the body). */
	quick_gotchas: z.array(z.string()).default([]),
	/** Which aspects came from the notes (covered), were written fresh (added), or are still thin. */
	coverage: z
		.object({
			covered: z.array(aspect).default([]),
			added: z.array(aspect).default([]),
			thin: z.array(aspect).default([]),
		})
		.optional(),
	/** Original inbox files merged into this page (paths relative to inbox/, now in archive/). */
	sources: z.array(z.string()).default([]),
	/** Papers and docs referenced on the page. */
	references: z.array(z.object({ title: z.string(), url: z.string().optional(), note: z.string().optional() })).default([]),
	practice,
	/** One entry per merge. `sections` are heading ids; used by the "What's new" banner. */
	changelog: z
		.array(
			z.object({
				// YAML may parse an unquoted date into a Date; normalise to an ISO string.
				date: z.union([z.string(), z.date()]).transform((d) => (typeof d === 'string' ? d : d.toISOString())),
				summary: z.string(),
				sections: z.array(z.string()).default([]),
			}),
		)
		.default([]),
	/** Stub pages for peripheral concepts. */
	stub: z.boolean().default(false),
});

export const collections = {
	docs: defineCollection({ loader: docsLoader(), schema: docsSchema({ extend: noteFields }) }),
	i18n: defineCollection({ loader: i18nLoader(), schema: i18nSchema() }),
};
