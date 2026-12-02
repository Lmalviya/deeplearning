import { useMemo, useState } from 'react';

/**
 * Live calculator: sliders / selects → formulas → numbers and stacked bars.
 *
 * <Calculator client:visible
 *   inputs={[{ id: 'r', label: 'Rank r', min: 1, max: 256, step: 1, value: 16, log: true }]}
 *   presets={[{ label: 'Llama-2-7B', values: { d: 4096, L: 32 } }]}
 *   outputs={[{ label: 'Trainable params', expr: '2*r*d*L', format: 'params' }]}
 *   bars={{ title: 'GPU memory', format: 'gb', series: [{ label: 'Full FT', parts: [{ label: 'Weights', expr: 'P*2' }] }] }} />
 *
 * Expressions are plain JavaScript over the input ids (Math functions available
 * without the `Math.` prefix). They are written by me in my own pages, never user input.
 */

export interface CalcInput {
	id: string;
	label: string;
	min?: number;
	max?: number;
	step?: number;
	value: number;
	/** Logarithmic slider (powers of two feel natural for ranks, batch sizes). */
	log?: boolean;
	unit?: string;
	options?: { label: string; value: number }[];
	hidden?: boolean;
}
export type Format = 'int' | 'params' | 'bytes' | 'gb' | 'mb' | 'pct' | 'x' | 'fixed' | 'sci' | 'flops' | 'tokens';
export interface CalcOutput {
	label: string;
	expr: string;
	format?: Format;
	digits?: number;
	note?: string;
	/** Highlight as the main result. */
	main?: boolean;
}
export interface CalcBars {
	title?: string;
	format?: Format;
	/** Optional reference line, e.g. GPU memory. */
	limit?: { label: string; expr: string };
	series: { label: string; parts: { label: string; expr: string }[] }[];
}
interface Props {
	title?: string;
	inputs: CalcInput[];
	presets?: { label: string; values: Record<string, number> }[];
	outputs?: CalcOutput[];
	bars?: CalcBars;
	caption?: string;
}

const MATH_NAMES = Object.getOwnPropertyNames(Math);

export function compile(expr: string, ids: string[]): (vals: number[]) => number {
	try {
		// eslint-disable-next-line no-new-func
		const fn = new Function(...ids, ...MATH_NAMES, `"use strict"; return (${expr});`);
		const mathVals = MATH_NAMES.map((k) => (Math as unknown as Record<string, unknown>)[k]);
		return (vals) => {
			try {
				const v = fn(...vals, ...mathVals);
				return typeof v === 'number' ? v : Number(v);
			} catch {
				return NaN;
			}
		};
	} catch {
		return () => NaN;
	}
}

export function formatValue(v: number, format: Format = 'fixed', digits = 2): string {
	if (!Number.isFinite(v)) return '—';
	const abs = Math.abs(v);
	const sig = (x: number, d = 3) => Number(x.toPrecision(d)).toLocaleString('en-US', { maximumFractionDigits: 3 });
	switch (format) {
		case 'int':
			return Math.round(v).toLocaleString('en-US');
		case 'params':
		case 'tokens': {
			const suffix = format === 'tokens' ? ' tokens' : '';
			if (abs >= 1e12) return sig(v / 1e12) + 'T' + suffix;
			if (abs >= 1e9) return sig(v / 1e9) + 'B' + suffix;
			if (abs >= 1e6) return sig(v / 1e6) + 'M' + suffix;
			if (abs >= 1e3) return sig(v / 1e3) + 'K' + suffix;
			return Math.round(v).toLocaleString('en-US') + suffix;
		}
		case 'flops':
			if (abs >= 1e18) return sig(v / 1e18) + ' EFLOP';
			if (abs >= 1e15) return sig(v / 1e15) + ' PFLOP';
			if (abs >= 1e12) return sig(v / 1e12) + ' TFLOP';
			if (abs >= 1e9) return sig(v / 1e9) + ' GFLOP';
			return sig(v) + ' FLOP';
		case 'bytes':
			if (abs >= 1e12) return sig(v / 1e12) + ' TB';
			if (abs >= 1e9) return sig(v / 1e9) + ' GB';
			if (abs >= 1e6) return sig(v / 1e6) + ' MB';
			if (abs >= 1e3) return sig(v / 1e3) + ' KB';
			return Math.round(v) + ' B';
		case 'gb':
			return (abs < 10 ? v.toFixed(2) : abs < 100 ? v.toFixed(1) : Math.round(v).toLocaleString('en-US')) + ' GB';
		case 'mb':
			return (abs < 10 ? v.toFixed(2) : Math.round(v).toLocaleString('en-US')) + ' MB';
		case 'pct':
			return (abs < 0.1 ? v.toFixed(4) : abs < 10 ? v.toFixed(2) : v.toFixed(1)) + '%';
		case 'x':
			return (abs < 10 ? v.toFixed(2) : v.toFixed(1)) + '×';
		case 'sci':
			return v.toExponential(digits);
		default:
			return v.toLocaleString('en-US', { maximumFractionDigits: digits });
	}
}

const toSlider = (inp: CalcInput, v: number) => (inp.log ? Math.log2(v) : v);
const fromSlider = (inp: CalcInput, s: number) => (inp.log ? Math.round(2 ** s) : s);

export default function Calculator({ title, inputs, presets, outputs = [], bars, caption }: Props) {
	const [vals, setVals] = useState<Record<string, number>>(() => Object.fromEntries(inputs.map((i) => [i.id, i.value])));
	const [preset, setPreset] = useState<number>(-1);
	const ids = inputs.map((i) => i.id);
	const arr = ids.map((k) => vals[k]);

	const outFns = useMemo(() => outputs.map((o) => compile(o.expr, ids)), [outputs]); // eslint-disable-line react-hooks/exhaustive-deps
	const barFns = useMemo(
		() => bars?.series.map((s) => s.parts.map((p) => compile(p.expr, ids))) ?? [],
		[bars], // eslint-disable-line react-hooks/exhaustive-deps
	);
	const limitFn = useMemo(() => (bars?.limit ? compile(bars.limit.expr, ids) : null), [bars]); // eslint-disable-line react-hooks/exhaustive-deps

	const barVals = barFns.map((parts) => parts.map((f) => Math.max(0, f(arr) || 0)));
	const limit = limitFn ? limitFn(arr) : null;
	const maxTotal = Math.max(1e-9, ...barVals.map((p) => p.reduce((a, b) => a + b, 0)), limit ?? 0);
	const partLabels: string[] = [];
	bars?.series.forEach((s) => s.parts.forEach((p) => !partLabels.includes(p.label) && partLabels.push(p.label)));
	const colorOf = (label: string) => `var(--fn-cat-${(partLabels.indexOf(label) % 12) + 1})`;

	const set = (id: string, v: number) => {
		setVals((s) => ({ ...s, [id]: v }));
		setPreset(-1);
	};

	return (
		<figure className="viz calc not-content">
			{title && <figcaption className="viz-title">{title}</figcaption>}
			{presets && presets.length > 0 && (
				<div className="chip-group calc-presets" role="group" aria-label="Presets">
					{presets.map((p, i) => (
						<button
							key={p.label}
							type="button"
							className="chip"
							aria-pressed={preset === i}
							onClick={() => {
								setVals((s) => ({ ...s, ...p.values }));
								setPreset(i);
							}}
						>
							{p.label}
						</button>
					))}
				</div>
			)}
			<div className="calc-inputs">
				{inputs
					.filter((i) => !i.hidden)
					.map((inp) =>
						inp.options ? (
							<label key={inp.id} className="field">
								<span className="field-label">{inp.label}</span>
								<select value={vals[inp.id]} onChange={(e) => set(inp.id, Number(e.target.value))}>
									{inp.options.map((o) => (
										<option key={o.label} value={o.value}>
											{o.label}
										</option>
									))}
								</select>
							</label>
						) : (
							<label key={inp.id} className="field field-range">
								<span className="field-label">
									{inp.label}
									<span className="num">
										{vals[inp.id].toLocaleString('en-US')}
										{inp.unit ? ` ${inp.unit}` : ''}
									</span>
								</span>
								<input
									type="range"
									min={inp.log ? Math.log2(inp.min ?? 1) : inp.min ?? 0}
									max={inp.log ? Math.log2(inp.max ?? 1024) : inp.max ?? 100}
									step={inp.log ? 1 : inp.step ?? 1}
									value={toSlider(inp, vals[inp.id])}
									onChange={(e) => set(inp.id, fromSlider(inp, Number(e.target.value)))}
								/>
							</label>
						),
					)}
			</div>
			{outputs.length > 0 && (
				<dl className="calc-outputs" aria-live="polite">
					{outputs.map((o, i) => (
						<div key={o.label} className={o.main ? 'is-main' : undefined}>
							<dt>{o.label}</dt>
							<dd className="num">{formatValue(outFns[i](arr), o.format, o.digits)}</dd>
							{o.note && <span className="calc-note">{o.note}</span>}
						</div>
					))}
				</dl>
			)}
			{bars && (
				<div className="calc-bars">
					{bars.title && <p className="calc-bars-title">{bars.title}</p>}
					{bars.series.map((s, si) => {
						const total = barVals[si].reduce((a, b) => a + b, 0);
						return (
							<div key={s.label} className="calc-bar-row">
								<span className="calc-bar-label">{s.label}</span>
								<div className="calc-bar-track">
									{barVals[si].map((v, pi) =>
										v > 0 ? (
											<span
												key={pi}
												className="calc-bar-seg"
												style={{ width: `${(v / maxTotal) * 100}%`, background: colorOf(s.parts[pi].label) }}
												title={`${s.parts[pi].label}: ${formatValue(v, bars.format)}`}
											/>
										) : null,
									)}
									{limit !== null && Number.isFinite(limit) && (
										<span className="calc-limit" style={{ left: `${(limit / maxTotal) * 100}%` }} aria-hidden="true" />
									)}
								</div>
								<span className={`calc-bar-total num${limit !== null && total > limit ? ' is-over' : ''}`}>
									{formatValue(total, bars.format)}
								</span>
							</div>
						);
					})}
					<ul className="calc-legend">
						{partLabels.map((l) => (
							<li key={l}>
								<span className="kg-swatch" style={{ background: colorOf(l) }} />
								{l}
							</li>
						))}
						{bars.limit && limit !== null && (
							<li>
								<span className="calc-limit-swatch" />
								{bars.limit.label}: {formatValue(limit, bars.format)}
							</li>
						)}
					</ul>
				</div>
			)}
			{caption && <p className="viz-caption">{caption}</p>}
		</figure>
	);
}
