import { defineCollection } from 'astro:content';
import { docsLoader, i18nLoader } from '@astrojs/starlight/loaders';
import { docsSchema, i18nSchema } from '@astrojs/starlight/schema';
import { z } from 'astro/zod';

/** Extra frontmatter every knowledge-base note may carry. All optional so
 *  utility pages (home, revise, graph) don't have to fill them in. */
const noteFields = z.object({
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
		.array(z.object({ label: z.string(), tex: z.string() }))
		.default([]),
});

export const collections = {
	docs: defineCollection({ loader: docsLoader(), schema: docsSchema({ extend: noteFields }) }),
	i18n: defineCollection({ loader: i18nLoader(), schema: i18nSchema() }),
};
