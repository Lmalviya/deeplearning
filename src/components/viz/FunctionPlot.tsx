import { useEffect, useMemo, useRef, useState } from 'react';
import { compile } from './Calculator';

/**
 * Plot one or more curves y = f(x; params) with live parameter sliders.
 *
 * <FunctionPlot client:visible
 *   x={[-3, 3]} xLabel="prediction error" yLabel="loss"
 *   params={[{ id: 'delta', label: 'Huber δ', min: 0.1, max: 3, step: 0.1, value: 1 }]}
 *   curves={[{ label: 'MSE', expr: 'x*x' }, { label: 'Huber', expr: 'abs(x) <= delta ? 0.5*x*x : delta*(abs(x)-0.5*delta)' }]} />
 */
export interface Curve {
	label: string;
	expr: string;
	dash?: boolean;
	/** Hide until the toggle is pressed. */
	hidden?: boolean;
}
export interface Param {
	id: string;
	label: string;
	min: number;
	max: number;
	step?: number;
	value: number;
}
interface Props {
	curves: Curve[];
	params?: Param[];
	x: [number, number];
	y?: [number, number];
	xLabel?: string;
	yLabel?: string;
	logX?: boolean;
	logY?: boolean;
	samples?: number;
	/** Vertical guide lines at x = expr (may use params). */
	marks?: { x: string; label: string }[];
	/** Format of the readout values. */
	digits?: number;
	height?: number;
	caption?: string;
	title?: string;
	/** Treat x as integer steps (e.g. training step, position). */
	integerX?: boolean;
}

const W = 640;
const PAD = { l: 52, r: 16, t: 14, b: 40 };

export default function FunctionPlot({
	curves,
	params = [],
	x: xr,
	y: yr,
	xLabel,
	yLabel,
	logX,
	logY,
	samples = 240,
	marks = [],
	digits = 3,
	height = 300,
	caption,
	title,
	integerX,
}: Props) {
	const [vals, setVals] = useState<Record<string, number>>(() => Object.fromEntries(params.map((p) => [p.id, p.value])));
	const [visible, setVisible] = useState<boolean[]>(() => curves.map((c) => !c.hidden));
	const [hoverX, setHoverX] = useState<number | null>(null);
	const svgRef = useRef<SVGSVGElement>(null);
	const H = height;
	const ids = ['x', ...params.map((p) => p.id)];
	const fns = useMemo(() => curves.map((c) => compile(c.expr, ids)), [curves]); // eslint-disable-line react-hooks/exhaustive-deps
	const markFns = useMemo(() => marks.map((m) => compile(m.x, ids.slice(1))), [marks]); // eslint-disable-line react-hooks/exhaustive-deps
	const pv = params.map((p) => vals[p.id]);

	const xs = useMemo(() => {
		const out: number[] = [];
		for (let i = 0; i <= samples; i++) {
			const t = i / samples;
			let v = logX ? Math.exp(Math.log(xr[0]) + t * (Math.log(xr[1]) - Math.log(xr[0]))) : xr[0] + t * (xr[1] - xr[0]);
			if (integerX) v = Math.round(v);
			out.push(v);
		}
		return integerX ? [...new Set(out)] : out;
	}, [xr, samples, logX, integerX]);

	const data = fns.map((f) => xs.map((x) => f([x, ...pv])));
	let [y0, y1] = yr ?? [Infinity, -Infinity];
	if (!yr) {
		data.forEach((d, i) =>
			visible[i] &&
			d.forEach((v) => {
				if (Number.isFinite(v) && (!logY || v > 0)) {
					y0 = Math.min(y0, v);
					y1 = Math.max(y1, v);
				}
			}),
		);
		if (!Number.isFinite(y0)) [y0, y1] = [0, 1];
		if (y0 === y1) [y0, y1] = [y0 - 1, y1 + 1];
		if (!logY) {
			const padY = (y1 - y0) * 0.06;
			y0 = y0 >= 0 && y0 - padY < 0 ? 0 : y0 - padY;
			y1 += padY;
		}
	}
	const sx = (x: number) =>
		PAD.l + (logX ? (Math.log(x) - Math.log(xr[0])) / (Math.log(xr[1]) - Math.log(xr[0])) : (x - xr[0]) / (xr[1] - xr[0])) * (W - PAD.l - PAD.r);
	const sy = (y: number) => {
		const t = logY ? (Math.log(y) - Math.log(y0)) / (Math.log(y1) - Math.log(y0)) : (y - y0) / (y1 - y0);
		return H - PAD.b - Math.max(-0.05, Math.min(1.05, t)) * (H - PAD.t - PAD.b);
	};
	const path = (d: number[]) => {
		let s = '';
		let pen = false;
		d.forEach((y, i) => {
			const ok = Number.isFinite(y) && (!logY || y > 0);
			if (!ok) {
				pen = false;
				return;
			}
			s += `${pen ? 'L' : 'M'}${sx(xs[i]).toFixed(1)},${sy(y).toFixed(1)}`;
			pen = true;
		});
		return s;
	};
	const ticks = (a: number, b: number, log?: boolean) => {
		if (log) {
			const out: number[] = [];
			for (let e = Math.floor(Math.log10(a)); e <= Math.ceil(Math.log10(b)); e++) if (10 ** e >= a && 10 ** e <= b) out.push(10 ** e);
			return out.length >= 2 ? out : [a, b];
		}
		const span = b - a;
		const step = 10 ** Math.floor(Math.log10(span / 5));
		const nice = [1, 2, 5, 10].map((m) => m * step).find((s) => span / s <= 6) ?? step * 10;
		const out: number[] = [];
		for (let v = Math.ceil(a / nice) * nice; v <= b + 1e-9; v += nice) out.push(Number(v.toPrecision(10)));
		return out;
	};
	const fmt = (v: number) => {
		const a = Math.abs(v);
		if (a !== 0 && (a >= 1e5 || a < 1e-3)) return v.toExponential(1);
		return Number(v.toPrecision(4)).toLocaleString('en-US');
	};

	useEffect(() => {
		const el = svgRef.current;
		if (!el) return;
		const move = (e: PointerEvent) => {
			const r = el.getBoundingClientRect();
			const px = ((e.clientX - r.left) / r.width) * W;
			if (px < PAD.l || px > W - PAD.r) return setHoverX(null);
			const t = (px - PAD.l) / (W - PAD.l - PAD.r);
			setHoverX(logX ? Math.exp(Math.log(xr[0]) + t * (Math.log(xr[1]) - Math.log(xr[0]))) : xr[0] + t * (xr[1] - xr[0]));
		};
		const leave = () => setHoverX(null);
		el.addEventListener('pointermove', move);
		el.addEventListener('pointerleave', leave);
		return () => {
			el.removeEventListener('pointermove', move);
			el.removeEventListener('pointerleave', leave);
		};
	}, [xr, logX]);

	const hx = hoverX === null ? null : integerX ? Math.round(hoverX) : hoverX;

	return (
		<figure className="viz fplot not-content">
			{title && <figcaption className="viz-title">{title}</figcaption>}
			{params.length > 0 && (
				<div className="calc-inputs">
					{params.map((p) => (
						<label key={p.id} className="field field-range">
							<span className="field-label">
								{p.label}
								<span className="num">{vals[p.id].toLocaleString('en-US', { maximumFractionDigits: 4 })}</span>
							</span>
							<input
								type="range"
								min={p.min}
								max={p.max}
								step={p.step ?? (p.max - p.min) / 100}
								value={vals[p.id]}
								onChange={(e) => setVals((s) => ({ ...s, [p.id]: Number(e.target.value) }))}
							/>
						</label>
					))}
				</div>
			)}
			{curves.length > 1 && (
				<div className="chip-group" role="group" aria-label="Curves">
					{curves.map((c, i) => (
						<button
							key={c.label}
							type="button"
							className="chip fplot-chip"
							aria-pressed={visible[i]}
							onClick={() => setVisible((v) => v.map((x, j) => (j === i ? !x : x)))}
						>
							<span className="kg-swatch" style={{ background: `var(--fn-cat-${(i % 12) + 1})` }} />
							{c.label}
						</button>
					))}
				</div>
			)}
			<svg ref={svgRef} viewBox={`0 0 ${W} ${H}`} className="fplot-svg" role="img" aria-label={`${title ?? 'Plot'}: ${curves.map((c) => c.label).join(', ')}`}>
				{ticks(y0, y1, logY).map((t) => (
					<g key={'y' + t}>
						<line x1={PAD.l} x2={W - PAD.r} y1={sy(t)} y2={sy(t)} className="fplot-grid" />
						<text x={PAD.l - 6} y={sy(t)} className="fplot-tick" textAnchor="end" dominantBaseline="middle">
							{fmt(t)}
						</text>
					</g>
				))}
				{ticks(xr[0], xr[1], logX).map((t) => (
					<text key={'x' + t} x={sx(t)} y={H - PAD.b + 16} className="fplot-tick" textAnchor="middle">
						{fmt(t)}
					</text>
				))}
				{y0 < 0 && y1 > 0 && !logY && <line x1={PAD.l} x2={W - PAD.r} y1={sy(0)} y2={sy(0)} className="fplot-axis" />}
				{xr[0] < 0 && xr[1] > 0 && !logX && <line x1={sx(0)} x2={sx(0)} y1={PAD.t} y2={H - PAD.b} className="fplot-axis" />}
				<line x1={PAD.l} x2={W - PAD.r} y1={H - PAD.b} y2={H - PAD.b} className="fplot-axis" />
				{marks.map((m, i) => {
					const mx = markFns[i](pv);
					if (!Number.isFinite(mx) || mx < xr[0] || mx > xr[1]) return null;
					return (
						<g key={m.label}>
							<line x1={sx(mx)} x2={sx(mx)} y1={PAD.t} y2={H - PAD.b} className="fplot-mark" />
							<text x={sx(mx) + 4} y={PAD.t + 10} className="fplot-tick">
								{m.label}
							</text>
						</g>
					);
				})}
				{data.map((d, i) =>
					visible[i] ? (
						<path
							key={curves[i].label}
							d={path(d)}
							className="fplot-line"
							style={{ stroke: `var(--fn-cat-${(i % 12) + 1})`, strokeDasharray: curves[i].dash ? '6 5' : undefined }}
						/>
					) : null,
				)}
				{hx !== null && (
					<g>
						<line x1={sx(hx)} x2={sx(hx)} y1={PAD.t} y2={H - PAD.b} className="fplot-hover" />
						{fns.map((f, i) => {
							const y = f([hx, ...pv]);
							return visible[i] && Number.isFinite(y) ? (
								<circle key={i} cx={sx(hx)} cy={sy(y)} r={3.5} style={{ fill: `var(--fn-cat-${(i % 12) + 1})` }} />
							) : null;
						})}
					</g>
				)}
				{xLabel && (
					<text x={(W + PAD.l) / 2} y={H - 6} className="fplot-label" textAnchor="middle">
						{xLabel}
					</text>
				)}
				{yLabel && (
					<text x={12} y={(H - PAD.b + PAD.t) / 2} className="fplot-label" textAnchor="middle" transform={`rotate(-90 12 ${(H - PAD.b + PAD.t) / 2})`}>
						{yLabel}
					</text>
				)}
			</svg>
			<div className="fplot-readout num" aria-live="off">
				{hx === null ? (
					<span className="pr-muted">Hover the plot to read values.</span>
				) : (
					<>
						<span>
							{xLabel ?? 'x'} = {fmt(hx)}
						</span>
						{fns.map((f, i) =>
							visible[i] ? (
								<span key={i}>
									<span className="kg-swatch" style={{ background: `var(--fn-cat-${(i % 12) + 1})` }} />
									{curves[i].label}: {(() => {
										const y = f([hx, ...pv]);
										return Number.isFinite(y) ? Number(y.toPrecision(digits + 1)).toLocaleString('en-US') : '—';
									})()}
								</span>
							) : null,
						)}
					</>
				)}
			</div>
			{caption && <p className="viz-caption">{caption}</p>}
		</figure>
	);
}
