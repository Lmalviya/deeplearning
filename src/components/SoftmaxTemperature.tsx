import { useId, useMemo, useState, type CSSProperties } from 'react';
import { motion, useReducedMotion } from 'motion/react';
import { scaleBand, scaleLinear } from 'd3';
import { entropy, fmt, softmax } from '../lib/linalg';

interface Props {
	logits: number[];
	labels?: string[];
	min?: number;
	max?: number;
	initial?: number;
	caption?: string;
}

const W = 560;
const H = 280;
const M = { top: 26, right: 12, bottom: 54, left: 40 };

export default function SoftmaxTemperature({ logits, labels, min = 0.1, max = 5, initial = 1, caption }: Props) {
	const id = useId();
	const [t, setT] = useState(initial);
	const reduce = useReducedMotion();
	const probs = useMemo(() => softmax(logits, t), [logits, t]);
	const names = labels ?? logits.map((_, i) => `z${i + 1}`);
	const argmax = probs.indexOf(Math.max(...probs));
	const H_bits = entropy(probs);
	const maxEntropy = Math.log2(logits.length);

	const x = scaleBand<number>()
		.domain(logits.map((_, i) => i))
		.range([M.left, W - M.right])
		.padding(0.28);
	const y = scaleLinear().domain([0, 1]).range([H - M.bottom, M.top]);
	const ticks = [0, 0.25, 0.5, 0.75, 1];

	const presets = [
		{ label: 'Sharp', value: 0.25 },
		{ label: 'Neutral', value: 1 },
		{ label: 'Flat', value: 4 },
	];

	return (
		<figure className="viz softmax-viz not-content" aria-labelledby={`${id}-cap`}>
			<div className="viz-controls">
				<label className="field field-range" htmlFor={`${id}-t`}>
					<span className="field-label">
						Temperature <span className="num">T = {t.toFixed(2)}</span>
					</span>
					<input
						id={`${id}-t`}
						type="range"
						min={min}
						max={max}
						step={0.05}
						value={t}
						onChange={(e) => setT(Number(e.target.value))}
						aria-valuetext={`Temperature ${t.toFixed(2)}`}
						style={{ '--fill': `${((t - min) / (max - min)) * 100}%` } as CSSProperties}
					/>
				</label>
				<div className="chip-group" role="group" aria-label="Temperature presets">
					{presets.map((p) => (
						<button
							key={p.label}
							type="button"
							className={`chip${Math.abs(t - p.value) < 0.01 ? ' is-active' : ''}`}
							onClick={() => setT(p.value)}
						>
							{p.label} <span className="num">{p.value}</span>
						</button>
					))}
				</div>
			</div>

			<div className="viz-canvas">
				<svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Softmax probabilities at temperature ${t.toFixed(2)}: ${probs.map((p, i) => `${names[i]} ${fmt(p, 2)}`).join(', ')}`}>
					{ticks.map((tk) => (
						<g key={tk} className="axis">
							<line x1={M.left} x2={W - M.right} y1={y(tk)} y2={y(tk)} className={tk === 0 ? 'axis-base' : 'grid'} />
							<text x={M.left - 8} y={y(tk)} dy="0.32em" textAnchor="end">
								{tk}
							</text>
						</g>
					))}
					{probs.map((p, i) => {
						const bx = x(i)!;
						const bw = x.bandwidth();
						return (
							<g key={i}>
								<motion.rect
									x={bx}
									width={bw}
									rx={4}
									className={i === argmax ? 'bar bar-max' : 'bar'}
									initial={false}
									animate={{ y: y(p), height: Math.max(0, y(0) - y(p)) }}
									transition={reduce ? { duration: 0 } : { type: 'spring', stiffness: 170, damping: 24 }}
								/>
								<motion.text
									x={bx + bw / 2}
									textAnchor="middle"
									className="bar-value"
									initial={false}
									animate={{ y: y(p) - 7 }}
									transition={reduce ? { duration: 0 } : { type: 'spring', stiffness: 170, damping: 24 }}
								>
									{fmt(p, 2)}
								</motion.text>
								<text x={bx + bw / 2} y={H - M.bottom + 20} textAnchor="middle" className="bar-label">
									{names[i]}
								</text>
								<text x={bx + bw / 2} y={H - M.bottom + 38} textAnchor="middle" className="bar-sub">
									z = {fmt(logits[i], 1)}
								</text>
							</g>
						);
					})}
				</svg>
			</div>

			<dl className="viz-stats">
				<div>
					<dt>Top probability</dt>
					<dd className="num">{fmt(probs[argmax], 3)}</dd>
				</div>
				<div>
					<dt>Entropy</dt>
					<dd className="num">
						{fmt(H_bits, 2)} / {fmt(maxEntropy, 2)} bits
					</dd>
				</div>
				<div>
					<dt>Regime</dt>
					<dd>{t < 0.5 ? 'Nearly argmax' : t > 2.5 ? 'Nearly uniform' : 'Balanced'}</dd>
				</div>
			</dl>
			{caption && (
				<figcaption id={`${id}-cap`} className="viz-caption">
					{caption}
				</figcaption>
			)}
		</figure>
	);
}
