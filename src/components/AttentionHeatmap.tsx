import { useId, useMemo, useState } from 'react';
import { scaleSqrt } from 'd3';
import { fmt, gaussian, hashString, matmul, mulberry32, randomMatrix, scale, softmaxRows, transpose, type Matrix } from '../lib/linalg';

interface Props {
	/** Sentence shown initially; the reader can edit it. */
	sentence: string;
	/** Longer inputs are truncated to keep cells legible. */
	maxTokens?: number;
	/** Model width and key width of the toy projections. */
	dModel?: number;
	dK?: number;
	/** Seed for the fixed random projection matrices. */
	seed?: number;
	/** Multiplies the scaled scores so the toy pattern is easier to see. */
	sharpness?: number;
	caption?: string;
}

function tokenize(s: string, max: number): string[] {
	return (s.toLowerCase().match(/[\p{L}\p{N}']+|[^\s\p{L}\p{N}]/gu) ?? []).slice(0, max);
}

/** Token embedding = hash-seeded Gaussian vector + sinusoidal position code. */
function embed(tokens: string[], d: number): Matrix {
	return tokens.map((tok, pos) => {
		const rand = mulberry32(hashString(tok));
		return Array.from({ length: d }, (_, k) => {
			const freq = 1 / Math.pow(100, (2 * Math.floor(k / 2)) / d);
			const pe = k % 2 === 0 ? Math.sin(pos * freq) : Math.cos(pos * freq);
			return gaussian(rand) + 0.6 * pe;
		});
	});
}

export default function AttentionHeatmap({
	sentence,
	maxTokens = 10,
	dModel = 16,
	dK = 8,
	seed = 7,
	sharpness = 1.6,
	caption,
}: Props) {
	const id = useId();
	const [text, setText] = useState(sentence);
	const [causal, setCausal] = useState(false);
	const [selected, setSelected] = useState<number | null>(null);
	const [hover, setHover] = useState<{ i: number; j: number } | null>(null);

	const tokens = useMemo(() => tokenize(text, maxTokens), [text, maxTokens]);
	const truncated = useMemo(() => tokenize(text, 999).length > maxTokens, [text, maxTokens]);

	const { Wq, Wk } = useMemo(() => {
		const rand = mulberry32(seed);
		const Wq = randomMatrix(dModel, dK, rand, 1 / Math.sqrt(dModel));
		const noise = randomMatrix(dModel, dK, rand, 1 / Math.sqrt(dModel));
		// Correlated W_K so similar tokens tend to attend to each other.
		const Wk = Wq.map((row, r) => row.map((x, c) => 0.75 * x + 0.65 * noise[r][c]));
		return { Wq, Wk };
	}, [seed, dModel, dK]);

	const weights = useMemo(() => {
		if (tokens.length === 0) return [];
		const X = embed(tokens, dModel);
		const S = scale(matmul(matmul(X, Wq), transpose(matmul(X, Wk))), sharpness / Math.sqrt(dK));
		const masked = S.map((row, i) => row.map((x, j) => (causal && j > i ? -Infinity : x)));
		return softmaxRows(masked);
	}, [tokens, Wq, Wk, dModel, dK, sharpness, causal]);

	const n = tokens.length;
	const intensity = scaleSqrt().domain([0, 1]).range([0, 100]).clamp(true);
	const sel = selected !== null && selected < n ? selected : null;
	const topKeys =
		sel !== null
			? weights[sel]
					.map((w, j) => ({ w, j }))
					.sort((a, b) => b.w - a.w)
					.slice(0, 3)
			: [];

	return (
		<figure className="viz heatmap not-content" aria-labelledby={`${id}-cap`}>
			<div className="viz-controls">
				<label className="field">
					<span className="field-label">Sentence</span>
					<input
						type="text"
						value={text}
						maxLength={120}
						onChange={(e) => {
							setText(e.target.value);
							setSelected(null);
						}}
						spellCheck={false}
					/>
				</label>
				<label className="toggle">
					<input type="checkbox" checked={causal} onChange={(e) => setCausal(e.target.checked)} />
					<span className="toggle-ui" aria-hidden="true" />
					Causal mask
				</label>
			</div>
			{truncated && <p className="viz-note">Showing the first {maxTokens} tokens.</p>}

			{n === 0 ? (
				<p className="viz-empty">Type a sentence to see its attention pattern.</p>
			) : (
				<div className="heatmap-scroll">
					<div
						className="heatmap-grid"
						style={{ gridTemplateColumns: `max-content repeat(${n}, minmax(2.35rem, 1fr))` }}
						role="grid"
						aria-label="Attention weights: rows are queries, columns are keys"
						onMouseLeave={() => setHover(null)}
					>
						<div role="row" className="hm-row">
							<div className="hm-corner" role="columnheader">
								<span>query ↓</span>
								<span>key →</span>
							</div>
							{tokens.map((t, j) => (
								<div key={`k${j}`} role="columnheader" className={`hm-col${hover?.j === j ? ' is-hot' : ''}`}>
									<span>{t}</span>
								</div>
							))}
						</div>
						{tokens.map((t, i) => (
							<div key={`r${i}`} role="row" className="hm-row" data-dim={sel !== null && sel !== i ? '' : undefined}>
								<div role="rowheader">
									<button
										type="button"
										className={`hm-rowlabel${sel === i ? ' is-selected' : ''}${hover?.i === i ? ' is-hot' : ''}`}
										aria-pressed={sel === i}
										onClick={() => setSelected(sel === i ? null : i)}
									>
										{t}
									</button>
								</div>
								{weights[i].map((w, j) => {
									const isMasked = causal && j > i;
									const p = intensity(w);
									return (
										<div
											key={j}
											role="gridcell"
											className={`hm-cell${isMasked ? ' is-masked' : ''}${hover?.i === i && hover?.j === j ? ' is-hover' : ''}`}
											style={
												isMasked
													? undefined
													: {
															background: `color-mix(in oklab, var(--fn-heat) ${p.toFixed(1)}%, var(--fn-heat-base))`,
															color: p > 58 ? 'var(--fn-on-heat)' : 'var(--fn-text)',
														}
											}
											aria-label={`${t} to ${tokens[j]}: ${isMasked ? 'masked' : fmt(w, 3)}`}
											onMouseEnter={() => setHover({ i, j })}
											onClick={() => setSelected(sel === i ? null : i)}
										>
											{isMasked ? '' : fmt(w, 2).replace(/^0/, '')}
										</div>
									);
								})}
							</div>
						))}
					</div>
				</div>
			)}

			<div className="heatmap-readout" aria-live="polite">
				{hover && n > 0 && hover.i < n && hover.j < n ? (
					<span>
						Query <b>{tokens[hover.i]}</b> → key <b>{tokens[hover.j]}</b>:{' '}
						<span className="num">{causal && hover.j > hover.i ? 'masked (−∞ before softmax)' : fmt(weights[hover.i][hover.j], 4)}</span>
					</span>
				) : sel !== null ? (
					<span>
						<b>{tokens[sel]}</b> attends most to{' '}
						{topKeys.map((k, idx) => (
							<span key={k.j}>
								{idx > 0 && ', '}
								<b>{tokens[k.j]}</b> <span className="num">{fmt(k.w, 2)}</span>
							</span>
						))}
						. Row sums to 1.
					</span>
				) : (
					<span>Hover a cell for its exact weight. Click a query token to highlight its row.</span>
				)}
			</div>
			<div className="heatmap-legend" aria-hidden="true">
				<span>0</span>
				<span className="legend-ramp" />
				<span>1</span>
			</div>
			{caption && (
				<figcaption id={`${id}-cap`} className="viz-caption">
					{caption}
				</figcaption>
			)}
		</figure>
	);
}
