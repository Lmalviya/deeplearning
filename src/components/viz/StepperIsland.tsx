import { useCallback, useEffect, useState } from 'react';

export interface StepGrid {
	caption?: string;
	rowLabels?: string[];
	colLabels?: string[];
	rows: (string | number)[][];
	/** Cells to highlight as [row, col]; use -1 for a whole row or column. */
	highlight?: [number, number][];
	/** Colour cells by numeric value (heatmap). */
	heat?: boolean;
}
export interface Step {
	title: string;
	html: string;
	grids?: StepGrid[];
	/** Small key/value readouts, e.g. running max, sum. */
	vars?: Record<string, string | number>;
}
interface Props {
	steps: Step[];
	title?: string;
	caption?: string;
}

function Grid({ g }: { g: StepGrid }) {
	const nums = g.rows.flat().filter((v): v is number => typeof v === 'number');
	const lo = Math.min(...nums);
	const hi = Math.max(...nums);
	const hl = (r: number, c: number) => g.highlight?.some(([hr, hc]) => (hr === r || hr === -1) && (hc === c || hc === -1));
	return (
		<div className="st-grid-wrap">
			<table className="st-grid">
				{g.caption && <caption>{g.caption}</caption>}
				{g.colLabels && (
					<thead>
						<tr>
							{g.rowLabels && <th />}
							{g.colLabels.map((c, i) => (
								<th key={i} scope="col">
									{c}
								</th>
							))}
						</tr>
					</thead>
				)}
				<tbody>
					{g.rows.map((row, r) => (
						<tr key={r}>
							{g.rowLabels && <th scope="row">{g.rowLabels[r]}</th>}
							{row.map((v, c) => {
								const t = g.heat && typeof v === 'number' && hi > lo ? (v - lo) / (hi - lo) : null;
								return (
									<td
										key={c}
										className={hl(r, c) ? 'is-hl' : undefined}
										style={
											t !== null
												? { background: `color-mix(in oklab, var(--fn-heat) ${Math.round(t * 70)}%, var(--fn-heat-base))` }
												: undefined
										}
									>
										{typeof v === 'number' ? Number(v.toPrecision(4)).toString() : v}
									</td>
								);
							})}
						</tr>
					))}
				</tbody>
			</table>
		</div>
	);
}

export default function StepperIsland({ steps, title, caption }: Props) {
	const [i, setI] = useState(0);
	const [playing, setPlaying] = useState(false);
	const go = useCallback((n: number) => setI(Math.max(0, Math.min(steps.length - 1, n))), [steps.length]);
	useEffect(() => {
		if (!playing) return;
		const t = window.setTimeout(() => (i >= steps.length - 1 ? setPlaying(false) : go(i + 1)), 2600);
		return () => window.clearTimeout(t);
	}, [playing, i, steps.length, go]);
	const step = steps[i];
	return (
		<figure
			className="viz stepper not-content"
			onKeyDown={(e) => {
				if (e.target instanceof HTMLElement && e.target.closest('input,textarea')) return;
				if (e.key === 'ArrowRight') go(i + 1);
				if (e.key === 'ArrowLeft') go(i - 1);
			}}
		>
			{title && <figcaption className="viz-title">{title}</figcaption>}
			<ol className="st-dots" aria-label="Steps">
				{steps.map((s, n) => (
					<li key={n}>
						<button type="button" aria-current={n === i ? 'step' : undefined} onClick={() => go(n)} title={s.title}>
							<span className="sr-only">Step </span>
							{n + 1}
						</button>
					</li>
				))}
			</ol>
			<div className="st-body" aria-live="polite">
				<p className="st-title">
					<span className="st-count">
						Step {i + 1} of {steps.length}
					</span>
					{step.title}
				</p>
				<div className="st-text" dangerouslySetInnerHTML={{ __html: step.html }} />
				{step.vars && (
					<dl className="st-vars num">
						{Object.entries(step.vars).map(([k, v]) => (
							<div key={k}>
								<dt>{k}</dt>
								<dd>{typeof v === 'number' ? Number(v.toPrecision(5)).toString() : v}</dd>
							</div>
						))}
					</dl>
				)}
				{step.grids && (
					<div className="st-grids">
						{step.grids.map((g, n) => (
							<Grid key={n} g={g} />
						))}
					</div>
				)}
			</div>
			<div className="st-controls">
				<button type="button" className="btn" onClick={() => go(i - 1)} disabled={i === 0}>
					← Back
				</button>
				<button
					type="button"
					className="btn btn-ghost"
					onClick={() => {
						if (i >= steps.length - 1) {
							go(0);
							setPlaying(true);
						} else setPlaying((p) => !p);
					}}
				>
					{playing ? 'Pause' : i >= steps.length - 1 ? 'Replay' : 'Play'}
				</button>
				<button type="button" className="btn btn-primary" onClick={() => go(i + 1)} disabled={i >= steps.length - 1}>
					Next →
				</button>
			</div>
			{caption && <p className="viz-caption">{caption}</p>}
		</figure>
	);
}
