// @ts-check
import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import react from '@astrojs/react';
import { unified } from '@astrojs/markdown-remark';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import remarkBaseLinks from './src/plugins/remark-base-links.mjs';
import remarkConceptLinks from './src/plugins/remark-concept-links.mjs';
import fs from 'node:fs';
import { AREAS } from './src/data/areas.mjs';

// GitHub Pages: set SITE (e.g. https://user.github.io) and BASE_PATH (e.g. /ml-notes)
// in the deploy workflow. Locally both default to the root.
const site = process.env.SITE ?? 'https://example.github.io';
const base = process.env.BASE_PATH ?? '/';

/** Sidebar = areas → topics → pages (pages ordered by `sidebar.order`). */
const hasPages = (/** @type {string} */ dir) =>
	fs.existsSync(`./src/content/docs/${dir}`) && fs.readdirSync(`./src/content/docs/${dir}`).some((f) => /\.mdx?$/.test(f));
const areaSidebar = AREAS.filter((a) => a.topics.some((t) => hasPages(`${a.id}/${t.id}`))).map((area) => ({
	label: area.label,
	collapsed: true,
	items: area.topics.filter((t) => hasPages(`${area.id}/${t.id}`)).map((topic) => ({
		label: topic.label,
		collapsed: true,
		items: [{ autogenerate: { directory: `${area.id}/${topic.id}` } }],
	})),
}));

export default defineConfig({
	site,
	base,
	trailingSlash: 'always',
	redirects: {
		'/deep-learning/attention-mechanism/': '/transformers/attention/scaled-dot-product-attention/',
		'/deep-learning/softmax/': '/foundations/building-blocks/softmax/',
		'/deep-learning/transformers/': '/transformers/architecture/transformer/',
		'/fine-tuning/peft/adapter-tuning/': '/fine-tuning/peft/adapters-prompt-prefix-tuning/',
		'/fine-tuning/peft/prompt-tuning/': '/fine-tuning/peft/adapters-prompt-prefix-tuning/',
		'/fine-tuning/peft/prefix-tuning/': '/fine-tuning/peft/adapters-prompt-prefix-tuning/',
		'/fine-tuning/foundations/fine-tuning-decision-framework/': '/fine-tuning/foundations/when-to-fine-tune/',
		'/fine-tuning/foundations/rag-vs-fine-tuning/': '/fine-tuning/foundations/when-to-fine-tune/',
		'/fine-tuning/foundations/capability-gap-diagnosis/': '/fine-tuning/foundations/when-to-fine-tune/',
		'/fine-tuning/objectives/instruction-tuning/': '/fine-tuning/sft/instruction-tuning/',
		'/fine-tuning/objectives/chat-templates/': '/fine-tuning/sft/sft-mechanics/',
		'/fine-tuning/objectives/knowledge-distillation/': '/fine-tuning/sft/knowledge-distillation/',
		'/fine-tuning/objectives/domain-adaptation/': '/fine-tuning/sft/continued-pretraining/',
		'/pretraining/objectives/exposure-bias/': '/post-training/failure-modes/exposure-bias-and-repetition/',
		'/alignment/foundations/why-alignment/': '/alignment/foundations/rl-fundamentals/',
		'/alignment/foundations/why-learn-from-feedback/': '/alignment/foundations/rl-fundamentals/',
		'/alignment/foundations/reading-path/': '/alignment/foundations/rl-fundamentals/',
		'/alignment/foundations/kl-regularized-objective/': '/alignment/foundations/kl-divergence/',
		'/alignment/foundations/policy-gradients/': '/alignment/methods/vanilla-policy-gradient/',
		'/alignment/methods/ppo-rlhf/': '/alignment/methods/ppo/',
		'/fine-tuning/sft/exposure-bias-and-repetition/': '/post-training/failure-modes/exposure-bias-and-repetition/',
		'/fine-tuning/failure-modes/exposure-bias-and-repetition/': '/post-training/failure-modes/exposure-bias-and-repetition/',
		'/fine-tuning/foundations/full-fine-tuning/': '/fine-tuning/peft/peft-overview/',
		'/transformers/attention/attention-masking/': '/transformers/attention/scaled-dot-product-attention/',
		'/transformers/attention/cross-attention/': '/transformers/attention/scaled-dot-product-attention/',
		'/transformers/efficient-attention/kv-cache/': '/transformers/attention/kv-cache-mqa-gqa-mla/',
		'/transformers/efficient-attention/mqa-gqa/': '/transformers/attention/kv-cache-mqa-gqa-mla/',
		'/transformers/efficient-attention/multi-head-latent-attention/': '/transformers/attention/kv-cache-mqa-gqa-mla/',
		'/transformers/efficient-attention/flash-attention/': '/transformers/attention/flash-attention/',
		'/transformers/position/sinusoidal-pe/': '/transformers/position/positional-encoding/',
		'/transformers/position/learned-pe/': '/transformers/position/positional-encoding/',
		'/transformers/position/alibi/': '/transformers/position/relative-position-and-alibi/',
		'/transformers/position/relative-position-bias/': '/transformers/position/relative-position-and-alibi/',
	},
	markdown: {
		processor: unified({
			remarkPlugins: [remarkMath, remarkConceptLinks, [remarkBaseLinks, { base }]],
			rehypePlugins: [[rehypeKatex, { strict: 'ignore' }]],
		}),
	},
	integrations: [
		starlight({
			title: 'Field Notes',
			description: 'A personal, interactive knowledge base for machine learning.',
			logo: { src: './src/assets/logo.svg', replacesTitle: false },
			favicon: '/favicon.svg',
			lastUpdated: false,
			disable404Route: true,
			routeMiddleware: './src/routeData.ts',
			customCss: [
				'katex/dist/katex.min.css',
				'@fontsource-variable/source-serif-4/index.css',
				'@fontsource-variable/source-serif-4/wght-italic.css',
				'@fontsource-variable/geist/index.css',
				'@fontsource-variable/jetbrains-mono/index.css',
				'./src/styles/theme.css',
				'./src/styles/note.css',
				'./src/styles/kb.css',
			],
			components: {
				ThemeProvider: './src/overrides/ThemeProvider.astro',
				ThemeSelect: './src/overrides/ThemeSelect.astro',
				PageTitle: './src/overrides/PageTitle.astro',
				MarkdownContent: './src/overrides/MarkdownContent.astro',
			},
			sidebar: [
				{
					label: 'Start here',
					items: [
						{ label: 'Home', link: '/' },
						{ label: 'Revise', slug: 'revise' },
						{ label: 'Knowledge graph', slug: 'graph' },
						{ label: 'Gotcha Log', slug: 'gotchas' },
						{ label: 'Missing Concepts', slug: 'missing-concepts' },
					],
				},
				...areaSidebar,
			],
			tableOfContents: { minHeadingLevel: 2, maxHeadingLevel: 3 },
		}),
		react(),
	],
	vite: {
		// Pre-bundle libraries that client components load with import(). Otherwise the dev
		// server discovers them mid-session, re-bundles, and a page can end up with two copies
		// of React ("Invalid hook call") until a full reload. Production builds are unaffected.
		optimizeDeps: {
			include: ['mermaid', '@codemirror/view', '@codemirror/state', '@codemirror/commands', '@codemirror/language', '@codemirror/lang-python', '@lezer/highlight', 'd3'],
		},
	},
});
