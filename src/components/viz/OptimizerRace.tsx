import { useMemo, useState } from 'react';

/**
 * Optimizer race on a 2-D loss surface. Each optimizer's path is computed
 * exactly from its update rule; drag the step slider to watch them move.
 *
 * <OptimizerRace client:visible surface="ravine" optimizers={['sgd', 'momentum', 'adam']} />
 */
type Surface = 'ravine' | 'saddle' | 'rosenbrock';
type Opt = 'sgd' | 'momentum' | 'nesterov' | 'adagrad' | 'rmsprop' | 'adam';

const SURF: Record<
	Surface,
	{ f: (x: number, y: number) => number; g: (x: number, y: number) => [number, number]; box: [number, number, number, number]; start: [number, number]; min: [number, number]; label: string }
> = {
	ravine: {
		label: 'Ravine: f = ½(x² + 100y²), 100× steeper across than along',
		f: (x, y) => 0.5 * (x * x + 100 * y * y),
		g: (x, y) => [x, 100 * y],
		box: [-5, 1, -1.2, 1.2],
		start: [-4.5, 0.9],
		min: [0, 0],
	},
	saddle: {
		label: 'Saddle: f = x²/2 − y²/2 + y⁴/8, flat ridge at y = 0',
		f: (x, y) => 0.5 * x * x - 0.5 * y * y + (y ** 4) / 8,
		g: (x, y) => [x, -y + (y ** 3) / 2],
		box: [-3, 3, -2.5, 2.5],
		start: [-2.8, 0.01],
		min: [0, Math.SQRT2],
	},
	rosenbrock: {
		label: 'Rosenbrock: f = (1 − x)² + 10(y − x²)², curved valley',
		f: (x, y) => (1 - x) ** 2 + 10 * (y - x * x) ** 2,
		g: (x, y) => [-2 * (1 - x) - 40 * x * (y - x * x), 20 * (y - x * x)],
		box: [-2, 2, -1, 3],
		start: [-1.5, 2.5],
		min: [1, 1],
	},
};

const DEFAULT_LR: Record<Surface, Record<Opt, number>> = {
	ravine: { sgd: 0.019, momentum: 0.01, nesterov: 0.01, adagrad: 0.9, rmsprop: 0.05, adam: 0.15 },
	saddle: { sgd: 0.1, momentum: 0.03, nesterov: 0.03, adagrad: 0.6, rmsprop: 0.05, adam: 0.1 },
	rosenbrock: { sgd: 0.008, momentum: 0.002, nesterov: 0.002, adagrad: 0.5, rmsprop: 0.02, adam: 0.08 },
};

const NAME: Record<Opt, string> = {
	sgd: 'SGD',
	momentum: 'Momentum (β = 0.9)',
	nesterov: 'Nesterov',
	adagrad: 'AdaGrad',
	rmsprop: 'RMSProp',
	adam: 'Adam',
};

function run(s: Surface, opt: Opt, lr: number, steps: number): [number, number][] {
	const { g, start } = SURF[s];
	let [x, y] = start;
	const path: [number, number][] = [[x, y]];
	let vx = 0, vy = 0, Gx = 0, Gy = 0, mx = 0, my = 0;
	const eps = 1e-8;
	for (let t = 1; t <= steps; t++) {
		let [gx, gy] = g(x, y);
		if (opt === 'nesterov') [gx, gy] = g(x - lr * 0.9 * vx, y - lr * 0.9 * vy);
		if (opt === 'sgd') {
			x -= lr * gx;
			y -= lr * gy;
		} else if (opt === 'momentum' || opt === 'nesterov') {
			vx = 0.9 * vx + gx;
			vy = 0.9 * vy + gy;
			x -= lr * vx;
			y -= lr * vy;
		} else if (opt === 'adagrad') {
			Gx += gx * gx;
			Gy += gy * gy;
			x -= (lr * gx) / (Math.sqrt(Gx) + eps);
			y -= (lr * gy) / (Math.sqrt(Gy) + eps);
		} else if (opt === 'rmsprop') {
			Gx = 0.9 * Gx + 0.1 * gx * gx;
			Gy = 0.9 * Gy + 0.1 * gy * gy;
			x -= (lr * gx) / (Math.sqrt(Gx) + eps);
			y -= (lr * gy) / (Math.sqrt(Gy) + eps);
		} else {
			mx = 0.9 * mx + 0.1 * gx;
			my = 0.9 * my + 0.1 * gy;
			Gx = 0.999 * Gx + 0.001 * gx * gx;
			Gy = 0.999 * Gy + 0.001 * gy * gy;
			const bc1 = 1 - 0.9 ** t;
			const bc2 = 1 - 0.999 ** t;
			x -= (lr * (mx / bc1)) / (Math.sqrt(Gx / bc2) + eps);
			y -= (lr * (my / bc1)) / (Math.sqrt(Gy / bc2) + eps);
		}
		if (!Number.isFinite(x) || !Number.isFinite(y) || Math.abs(x) > 1e6 || Math.abs(y) > 1e6) {
			path.push([NaN, NaN]);
			break;
		}
		path.push([x, y]);
	}
	return path;
}

interface Props {
	surface?: Surface;
	optimizers?: Opt[];
	steps?: number;
	caption?: string;
	allowSurfaceSwitch?: boolean;
}

export default function OptimizerRace({ surface: s0 = 'ravine', optimizers = ['sgd', 'momentum', 'adam'], steps = 150, caption, allowSurfaceSwitch = true }: Props) {
	const [surface, setSurface] = useState<Surface>(s0);
	const [scale, setScale] = useState(1);
	const [t, setT] = useState(steps);
	const S = SURF[surface];
	const paths = useMemo(() => optimizers.map((o) => run(surface, o, DEFAULT_LR[surface][o] * scale, steps)), [surface, optimizers, scale, steps]);
	const [x0, x1, y0, y1] = S.box;
	const W = 600;
	const H = Math.round((W * (y1 - y0)) / (x1 - x0));
	const sx = (x: number) => ((x - x0) / (x1 - x0)) * W;
	const sy = (y: number) => H - ((y - y0) / (y1 - y0)) * H;

	const cells = useMemo(() => {
		const N = 48;
		const M = Math.round((N * H) / W);
		const vals: { x: number; y: number; v: number }[] = [];
		for (let i = 0; i < N; i++)
			for (let j = 0; j < M; j++) {
				const x = x0 + ((i + 0.5) / N) * (x1 - x0);
				const y = y0 + ((j + 0.5) / M) * (y1 - y0);
				vals.push({ x, y, v: S.f(x, y) });
			}
		const fs = vals.map((c) => c.v);
		const lo = Math.min(...fs);
		const hi = Math.max(...fs);
		return { N, M, vals: vals.map((c) => ({ ...c, t: Math.log1p(c.v - lo) / Math.log1p(hi - lo) })) };
	}, [surface]); // eslint-disable-line react-hooks/exhaustive-deps

	return (
		<figure className="viz optrace not-content">
			<p className="viz-title">{S.label}</p>
			{allowSurfaceSwitch && (
				<div className="chip-group" role="group" aria-label="Loss surface">
					{(Object.keys(SURF) as Surface[]).map((k) => (
						<button key={k} type="button" className="chip" aria-pressed={surface === k} onClick={() => setSurface(k)}>
							{k[0].toUpperCase() + k.slice(1)}
						</button>
					))}
				</div>
			)}
			<div className="calc-inputs">
				<label className="field field-range">
					<span className="field-label">
						Step <span className="num">{t}</span>
					</span>
					<input type="range" min={0} max={steps} value={t} onChange={(e) => setT(Number(e.target.value))} />
				</label>
				<label className="field field-range">
					<span className="field-label">
						Learning-rate multiplier <span className="num">{scale.toFixed(2)}×</span>
					</span>
					<input type="range" min={0.25} max={2.5} step={0.05} value={scale} onChange={(e) => setScale(Number(e.target.value))} />
				</label>
			</div>
			<svg viewBox={`0 0 ${W} ${H}`} className="fplot-svg" role="img" aria-label="Optimizer paths on the loss surface">
				{cells.vals.map((c, k) => (
					<rect
						key={k}
						x={sx(c.x - (x1 - x0) / cells.N / 2)}
						y={sy(c.y + (y1 - y0) / cells.M / 2)}
						width={W / cells.N + 0.5}
						height={H / cells.M + 0.5}
						style={{ fill: `color-mix(in oklab, var(--fn-heat) ${Math.round((1 - c.t) * 55)}%, var(--fn-heat-base))` }}
					/>
				))}
				<circle cx={sx(S.min[0])} cy={sy(S.min[1])} r={6} className="or-min" />
				{paths.map((p, i) => {
					const seg = p.slice(0, t + 1).filter(([x, y]) => Number.isFinite(x) && Number.isFinite(y));
					const d = seg.map(([x, y], k) => `${k ? 'L' : 'M'}${sx(Math.max(x0 - 1, Math.min(x1 + 1, x))).toFixed(1)},${sy(Math.max(y0 - 1, Math.min(y1 + 1, y))).toFixed(1)}`).join('');
					const last = seg[seg.length - 1];
					return (
						<g key={optimizers[i]} style={{ color: `var(--fn-cat-${i + 1})` }}>
							<path d={d} className="or-path" />
							{last && <circle cx={sx(last[0])} cy={sy(last[1])} r={4.5} className="or-head" />}
						</g>
					);
				})}
				<circle cx={sx(S.start[0])} cy={sy(S.start[1])} r={4} className="or-start" />
			</svg>
			<ul className="calc-legend or-legend">
				{optimizers.map((o, i) => {
					const p = paths[i];
					const pt = p[Math.min(t, p.length - 1)];
					const diverged = !Number.isFinite(pt[0]);
					const loss = diverged ? Infinity : S.f(pt[0], pt[1]) - S.f(S.min[0], S.min[1]);
					return (
						<li key={o}>
							<span className="kg-swatch" style={{ background: `var(--fn-cat-${i + 1})` }} />
							{NAME[o]} · lr {(DEFAULT_LR[surface][o] * scale).toPrecision(2)} ·{' '}
							<span className="num">{diverged ? 'diverged' : `gap to min ${loss < 1e-4 ? loss.toExponential(1) : loss.toPrecision(3)}`}</span>
						</li>
					);
				})}
			</ul>
			{caption && <p className="viz-caption">{caption}</p>}
		</figure>
	);
}
