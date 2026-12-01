import { useEffect, useId, useMemo, useRef, useState, type KeyboardEvent, type ReactNode } from 'react';
import { AnimatePresence, motion, useReducedMotion } from 'motion/react';
import katex from 'katex';
import { fmt, matmul, scale, softmaxRows, transpose, type Matrix } from '../lib/linalg';

export interface Step {
	title: string;
	caption: string;
}

interface Props {
	/** Token labels for the rows (queries) and key columns. */
	tokens: string[];
	Q: Matrix;
	K: Matrix;
	V: Matrix;
	/** Exactly five steps: inputs, QKᵀ, scale, softmax, ×V. */
	steps: Step[];
	/** Milliseconds per step while playing. */
	interval?: number;
}

const FORMULA = String.raw`\htmlClass{fp fp-softmax}{\mathrm{softmax}}\!\left(\frac{\htmlClass{fp fp-q}{Q}\,\htmlClass{fp fp-k}{K^{\top}}}{\htmlClass{fp fp-scale}{\sqrt{d_k}}}\right)\htmlClass{fp fp-v}{V}`;

function MatrixView({
	name,
	m,
	rows,
	cols,
	heat = false,
	emphasis = false,
	sums = false,
}: {
	name: ReactNode;
	m: Matrix;
	rows?: string[];
	cols?: string[];
	heat?: boolean;
	emphasis?: boolean;
	sums?: boolean;
}) {
	const maxAbs = Math.max(...m.flat().map(Math.abs), 1e-9);
	return (
		<div className={`mx${emphasis ? ' is-emphasis' : ''}`}>
			<div className="mx-head">
				<span className="mx-name">{name}</span>
				<span className="mx-shape">
					{m.length} × {m[0].length}
				</span>
			</div>
			<table className="mx-table">
				{cols && (
					<thead>
						<tr>
							{rows && <th aria-hidden="true" />}
							{cols.map((c, j) => (
								<th key={j} scope="col">
									{c}
								</th>
							))}
							{sums && <th scope="col">Σ</th>}
						</tr>
					</thead>
				)}
				<tbody>
					{m.map((row, i) => (
						<tr key={i}>
							{rows && <th scope="row">{rows[i]}</th>}
							{row.map((v, j) => {
								const p = heat ? v * 100 : (Math.abs(v) / maxAbs) * 38;
								const tint = heat ? 'var(--fn-heat)' : v >= 0 ? 'var(--fn-heat)' : 'var(--fn-note)';
								return (
									<td
										key={j}
										style={{
											background: `color-mix(in oklab, ${tint} ${p.toFixed(0)}%, var(--fn-surface))`,
											color: heat && p > 58 ? 'var(--fn-on-heat)' : undefined,
										}}
									>
										{fmt(v, 2)}
									</td>
								);
							})}
							{sums && <td className="mx-sum">{fmt(row.reduce((s, x) => s + x, 0), 2)}</td>}
						</tr>
					))}
				</tbody>
			</table>
		</div>
	);
}

const Op = ({ children }: { children: ReactNode }) => (
	<span className="mx-op" aria-hidden="true">
		{children}
	</span>
);

export default function StepAnimation({ tokens, Q, K, V, steps, interval = 2800 }: Props) {
	const id = useId();
	const [step, setStep] = useState(0);
	const [playing, setPlaying] = useState(false);
	const reduce = useReducedMotion();
	const timer = useRef<number | undefined>(undefined);
	const last = steps.length - 1;

	const dk = K[0].length;
	const calc = useMemo(() => {
		const S = matmul(Q, transpose(K));
		const Sc = scale(S, 1 / Math.sqrt(dk));
		const A = softmaxRows(Sc);
		const O = matmul(A, V);
		return { S, Sc, A, O };
	}, [Q, K, V, dk]);

	const formulaHtml = useMemo(
		() => katex.renderToString(FORMULA, { displayMode: true, throwOnError: false, trust: true, strict: 'ignore' }),
		[],
	);

	useEffect(() => {
		if (!playing) return;
		timer.current = window.setTimeout(() => {
			if (step >= last) setPlaying(false);
			else setStep((s) => s + 1);
		}, interval);
		return () => window.clearTimeout(timer.current);
	}, [playing, step, last, interval]);

	function play() {
		if (playing) return setPlaying(false);
		if (step >= last) setStep(0);
		setPlaying(true);
	}

	function onKey(e: KeyboardEvent) {
		if (e.key === 'ArrowRight') {
			e.preventDefault();
			setStep((s) => Math.min(last, s + 1));
		} else if (e.key === 'ArrowLeft') {
			e.preventDefault();
			setStep((s) => Math.max(0, s - 1));
		}
	}

	const dimLabels = (n: number, prefix: string) => Array.from({ length: n }, (_, j) => `${prefix}${j + 1}`);
	const stages: ReactNode[] = [
		<>
			<MatrixView name="Q" m={Q} rows={tokens} cols={dimLabels(dk, 'd')} emphasis />
			<MatrixView name="K" m={K} rows={tokens} cols={dimLabels(dk, 'd')} emphasis />
			<MatrixView name="V" m={V} rows={tokens} cols={dimLabels(V[0].length, 'v')} emphasis />
		</>,
		<>
			<MatrixView name="Q" m={Q} rows={tokens} />
			<Op>·</Op>
			<MatrixView name={<>K<sup>⊤</sup></>} m={transpose(K)} cols={tokens} />
			<Op>=</Op>
			<MatrixView name="S" m={calc.S} rows={tokens} cols={tokens} emphasis />
		</>,
		<>
			<MatrixView name="S" m={calc.S} rows={tokens} cols={tokens} />
			<Op>
				÷ √{dk} = {fmt(Math.sqrt(dk), 2)}
			</Op>
			<MatrixView name="S / √dₖ" m={calc.Sc} rows={tokens} cols={tokens} emphasis />
		</>,
		<>
			<MatrixView name="S / √dₖ" m={calc.Sc} rows={tokens} cols={tokens} />
			<Op>softmax per row →</Op>
			<MatrixView name="A" m={calc.A} rows={tokens} cols={tokens} heat sums emphasis />
		</>,
		<>
			<MatrixView name="A" m={calc.A} rows={tokens} cols={tokens} heat />
			<Op>·</Op>
			<MatrixView name="V" m={V} rows={tokens} />
			<Op>=</Op>
			<MatrixView name="Output" m={calc.O} rows={tokens} cols={dimLabels(V[0].length, 'v')} emphasis />
		</>,
	];

	return (
		<figure className="viz stepper not-content" data-step={step} aria-labelledby={`${id}-title`}>
			<div className="stepper-formula" aria-hidden="true" dangerouslySetInnerHTML={{ __html: formulaHtml }} />

			<ol className="stepper-rail" aria-label="Steps">
				{steps.map((s, k) => (
					<li key={k}>
						<button
							type="button"
							className={`rail-step${k === step ? ' is-current' : ''}${k < step ? ' is-done' : ''}`}
							aria-current={k === step ? 'step' : undefined}
							onClick={() => {
								setPlaying(false);
								setStep(k);
							}}
						>
							<span className="rail-num">{k + 1}</span>
							<span className="rail-label">{s.title}</span>
						</button>
					</li>
				))}
			</ol>

			<div className="stepper-body" tabIndex={0} onKeyDown={onKey} aria-label="Step visualization. Use left and right arrow keys to move between steps.">
				<AnimatePresence mode="wait" initial={false}>
					<motion.div
						key={step}
						initial={reduce ? { opacity: 0 } : { opacity: 0, y: 10 }}
						animate={{ opacity: 1, y: 0 }}
						exit={reduce ? { opacity: 0 } : { opacity: 0, y: -10 }}
						transition={{ duration: reduce ? 0 : 0.32, ease: [0.2, 0.7, 0.2, 1] }}
					>
						<p className="stepper-caption" aria-live="polite">
							<b id={`${id}-title`}>
								Step {step + 1} of {steps.length}: {steps[step].title}.
							</b>{' '}
							{steps[step].caption}
						</p>
						<div className="stepper-stage">{stages[step]}</div>
					</motion.div>
				</AnimatePresence>
			</div>

			<div className="stepper-controls">
				<button type="button" className="btn" onClick={() => setStep((s) => Math.max(0, s - 1))} disabled={step === 0}>
					← Prev
				</button>
				<button type="button" className="btn btn-primary" onClick={play} aria-pressed={playing}>
					{playing ? 'Pause' : step >= last ? 'Replay' : 'Play'}
				</button>
				<button type="button" className="btn" onClick={() => setStep((s) => Math.min(last, s + 1))} disabled={step === last}>
					Next →
				</button>
				<div className="stepper-progress" aria-hidden="true">
					<motion.span
						initial={false}
						animate={{ scaleX: (step + 1) / steps.length }}
						transition={{ duration: reduce ? 0 : 0.35 }}
					/>
				</div>
			</div>
		</figure>
	);
}
