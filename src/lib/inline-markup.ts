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
