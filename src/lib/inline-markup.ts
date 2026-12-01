import katex from 'katex';

const escapeHtml = (s: string) =>
	s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

/**
 * Tiny inline formatter for strings that live in frontmatter or props:
 * `code`, **bold**, *italic* and $inline math$. Input is escaped first.
 */
export function inlineMarkup(src: string): string {
	const parts = src.split(/(\$[^$]+\$|`[^`]+`)/g);
	return parts
		.map((part) => {
			if (part.startsWith('$') && part.endsWith('$') && part.length > 2) {
				return katex.renderToString(part.slice(1, -1), { throwOnError: false, strict: 'ignore' });
			}
			if (part.startsWith('`') && part.endsWith('`') && part.length > 2) {
				return `<code>${escapeHtml(part.slice(1, -1))}</code>`;
			}
			return escapeHtml(part)
				.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
				.replace(/\*([^*]+)\*/g, '<em>$1</em>');
		})
		.join('');
}

/**
 * Block formatter for multi-line strings in frontmatter (practice answers,
 * scripts): blank lines separate paragraphs, "- " lines become a list,
 * "1. " lines an ordered list. Inline markup applies inside each block.
 */
export function blockMarkup(src: string): string {
	const blocks = src.trim().split(/\n\s*\n/);
	return blocks
		.map((block) => {
			const lines = block.split('\n').map((l) => l.trim()).filter(Boolean);
			if (lines.length && lines.every((l) => /^[-*] /.test(l)))
				return `<ul>${lines.map((l) => `<li>${inlineMarkup(l.slice(2))}</li>`).join('')}</ul>`;
			if (lines.length && lines.every((l) => /^\d+[.)] /.test(l)))
				return `<ol>${lines.map((l) => `<li>${inlineMarkup(l.replace(/^\d+[.)] /, ''))}</li>`).join('')}</ol>`;
			return `<p>${inlineMarkup(lines.join(' '))}</p>`;
		})
		.join('');
}
