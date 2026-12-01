import { useEffect, useId, useRef, useState } from 'react';

/**
 * Mermaid diagram themed with the site's tokens. Re-renders when the theme
 * switches. Mermaid itself is loaded lazily, only when a diagram scrolls into view.
 *
 * <Mermaid client:visible caption="…" chart={`flowchart LR\n A --> B`} />
 */
interface Props {
	chart: string;
	caption?: string;
}

const css = (name: string) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

export default function Mermaid({ chart, caption }: Props) {
	const ref = useRef<HTMLDivElement>(null);
	const raw = useId().replace(/[^a-zA-Z0-9]/g, '');
	const [error, setError] = useState<string | null>(null);
	const [theme, setTheme] = useState<string>('');

	useEffect(() => {
		const read = () => setTheme(document.documentElement.dataset.theme ?? 'dark');
		read();
		const mo = new MutationObserver(read);
		mo.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
		return () => mo.disconnect();
	}, []);

	useEffect(() => {
		if (!theme) return;
		let cancelled = false;
		(async () => {
			try {
				const { default: mermaid } = await import('mermaid');
				const font = css('--fn-font-sans') || 'sans-serif';
				mermaid.initialize({
					startOnLoad: false,
					securityLevel: 'strict',
					theme: 'base',
					fontFamily: font,
					flowchart: { curve: 'basis', htmlLabels: true, padding: 12 },
					themeVariables: {
						darkMode: theme !== 'light',
						fontFamily: font,
						fontSize: '15px',
						background: css('--fn-surface'),
						primaryColor: css('--fn-surface-2'),
						primaryTextColor: css('--fn-text-strong'),
						primaryBorderColor: css('--fn-border-strong'),
						secondaryColor: css('--fn-accent-soft'),
						tertiaryColor: css('--fn-surface'),
						lineColor: css('--fn-muted'),
						textColor: css('--fn-text'),
						mainBkg: css('--fn-surface-2'),
						nodeBorder: css('--fn-border-strong'),
						clusterBkg: css('--fn-surface'),
						clusterBorder: css('--fn-border'),
						edgeLabelBackground: css('--fn-surface'),
						noteBkgColor: css('--fn-accent-soft'),
						noteTextColor: css('--fn-text'),
						noteBorderColor: css('--fn-accent'),
						actorBkg: css('--fn-surface-2'),
						actorBorder: css('--fn-border-strong'),
						actorTextColor: css('--fn-text-strong'),
						signalColor: css('--fn-text'),
						signalTextColor: css('--fn-text'),
					},
				});
				const { svg } = await mermaid.render(`mmd-${raw}-${theme}`, chart.trim());
				if (!cancelled && ref.current) {
					ref.current.innerHTML = svg;
					setError(null);
				}
			} catch (e) {
				if (!cancelled) setError((e as Error).message ?? String(e));
			}
		})();
		return () => {
			cancelled = true;
		};
	}, [chart, theme, raw]);

	return (
		<figure className="viz mermaid-fig not-content">
			<div ref={ref} className="mermaid-out" aria-label={caption ?? 'Diagram'} role="img">
				{!error && <p className="kg-loading">Drawing diagram…</p>}
			</div>
			{error && (
				<pre className="mermaid-error">
					Diagram failed to render: {error}
					{'\n\n'}
					{chart}
				</pre>
			)}
			{caption && <figcaption className="viz-caption">{caption}</figcaption>}
		</figure>
	);
}
