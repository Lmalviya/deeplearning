import { useState } from 'react';

export type Verdict = 'best' | 'ok' | 'no';
export interface DrillOption {
	label: string;
	verdict: Verdict;
	html: string;
}
export interface DrillStage {
	html: string;
	options: DrillOption[];
	whyHtml: string;
}
export interface Drill {
	title: string;
	stages: DrillStage[];
}

const VERDICT_TEXT: Record<Verdict, string> = { best: 'Best fit', ok: 'Workable, not the best', no: 'Poor fit' };

/** A problem, then one or more twists. Pick a method at each stage; see why. */
export default function ScenarioDrillIsland({ title, drills }: { title?: string; drills: Drill[] }) {
	const [d, setD] = useState(0);
	const [stage, setStage] = useState(0);
	const [picked, setPicked] = useState<number | null>(null);
	const drill = drills[d];
	const st = drill.stages[stage];
	const go = (nd: number) => {
		setD(nd);
		setStage(0);
		setPicked(null);
	};
	const choice = picked === null ? null : st.options[picked];

	return (
		<figure className="viz sdrill not-content">
			{title && <figcaption className="viz-title">{title}</figcaption>}
			<div className="sd-tabs" role="tablist">
				{drills.map((x, i) => (
					<button key={i} type="button" role="tab" aria-selected={i === d} className={`sd-tab${i === d ? ' is-on' : ''}`} onClick={() => go(i)}>
						{i + 1}. {x.title}
					</button>
				))}
			</div>
			<p className="sd-stage-label">{stage === 0 ? 'The problem' : `Twist ${stage}`}</p>
			<div className="sd-prompt" dangerouslySetInnerHTML={{ __html: st.html }} />
			<div className="dt-options">
				{st.options.map((o, i) => (
					<button
						key={o.label}
						type="button"
						className={`btn sd-opt${picked === i ? ` sd-${o.verdict}` : ''}`}
						aria-pressed={picked === i}
						onClick={() => setPicked(i)}
					>
						{o.label}
					</button>
				))}
			</div>
			{choice && (
				<div className={`sd-feedback sd-fb-${choice.verdict}`} aria-live="polite">
					<strong>{VERDICT_TEXT[choice.verdict]}.</strong>
					<div dangerouslySetInnerHTML={{ __html: choice.html }} />
					<span className="pr-answer-label">Reasoning</span>
					<div dangerouslySetInnerHTML={{ __html: st.whyHtml }} />
				</div>
			)}
			<div className="st-controls">
				{choice && stage < drill.stages.length - 1 && (
					<button type="button" className="btn" onClick={() => (setStage(stage + 1), setPicked(null))}>
						Now the problem changes →
					</button>
				)}
				{choice && stage === drill.stages.length - 1 && d < drills.length - 1 && (
					<button type="button" className="btn" onClick={() => go(d + 1)}>
						Next drill →
					</button>
				)}
				{(stage > 0 || picked !== null) && (
					<button type="button" className="btn btn-ghost" onClick={() => go(d)}>
						Restart this drill
					</button>
				)}
			</div>
		</figure>
	);
}
