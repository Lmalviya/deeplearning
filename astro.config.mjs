// @ts-check
import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import react from '@astrojs/react';
import { unified } from '@astrojs/markdown-remark';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import remarkBaseLinks from './src/plugins/remark-base-links.mjs';

// GitHub Pages: set SITE (e.g. https://user.github.io) and BASE_PATH (e.g. /ml-notes)
// in the deploy workflow. Locally both default to the root.
const site = process.env.SITE ?? 'https://example.github.io';
const base = process.env.BASE_PATH ?? '/';

export default defineConfig({
	site,
	base,
	trailingSlash: 'always',
	markdown: {
		processor: unified({
			remarkPlugins: [remarkMath, [remarkBaseLinks, { base }]],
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
			customCss: [
				'katex/dist/katex.min.css',
				'@fontsource-variable/source-serif-4/index.css',
				'@fontsource-variable/source-serif-4/wght-italic.css',
				'@fontsource-variable/geist/index.css',
				'@fontsource-variable/jetbrains-mono/index.css',
				'./src/styles/theme.css',
				'./src/styles/note.css',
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
						{ label: 'Revision queue', slug: 'revise' },
						{ label: 'Knowledge graph', slug: 'graph' },
					],
				},
				{ label: 'Deep learning', items: [{ autogenerate: { directory: 'deep-learning' } }] },
			],
			tableOfContents: { minHeadingLevel: 2, maxHeadingLevel: 3 },
		}),
		react(),
	],
});
