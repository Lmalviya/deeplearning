import { useState } from 'react';

export interface DTNode {
	id: string;
	q: string;
	help?: string;
	options: { label: string; next?: string; result?: string }[];
}
export interface DTResult {
	id: string;
	title: string;
	html: string;
	href?: string;
}
interface Props {
	title?: string;
	start: string;
	nodes: DTNode[];
	results: DTResult[];
}

type Choice = { node: DTNode; label: string; next?: string; result?: string };

export default function DecisionTreeIsland({ title, start, nodes, results }: Props) {
	const [trail, setTrail] = useState<Choice[]>([]);
	const last = trail[trail.length - 1];
	const result = last?.result ? results.find((r) => r.id === last.result) : undefined;
	const node = result ? undefined : nodes.find((n) => n.id === (last ? last.next : start));

	return (
		<figure className="viz dtree not-content">
			{title && <figcaption className="viz-title">{title}</figcaption>}
			{trail.length > 0 && (
				<ol className="dt-path">
					{trail.map((c, i) => (
						<li key={i}>
							<span className="dt-q">{c.node.q}</span>
							<span className="dt-a">{c.label}</span>
						</li>
					))}
				</ol>
			)}
			{result ? (
				<div className="dt-result" aria-live="polite">
					<span className="pr-answer-label">Recommendation</span>
					<strong className="dt-result-title">{result.title}</strong>
					<div dangerouslySetInnerHTML={{ __html: result.html }} />
					{result.href && (
						<a className="dt-link" href={result.href}>
							Read the {result.title} page
						</a>
					)}
				</div>
			) : node ? (
				<div className="dt-node" aria-live="polite">
					<p className="dt-question">{node.q}</p>
					{node.help && <p className="dt-help">{node.help}</p>}
					<div className="dt-options">
						{node.options.map((o) => (
							<button key={o.label} type="button" className="btn" onClick={() => setTrail((t) => [...t, { node, ...o }])}>
								{o.label}
							</button>
						))}
					</div>
				</div>
			) : (
				<p className="pr-muted">This branch is not defined.</p>
			)}
			{trail.length > 0 && (
				<div className="st-controls">
					<button type="button" className="btn btn-ghost" onClick={() => setTrail((t) => t.slice(0, -1))}>
						← Back one step
					</button>
					<button type="button" className="btn btn-ghost" onClick={() => setTrail([])}>
						Start over
					</button>
				</div>
			)}
		</figure>
	);
}
