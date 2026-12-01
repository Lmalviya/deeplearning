import { useMemo, useState } from 'react';

/**
 * Forward vs reverse KL. P is a fixed two-peaked distribution; Q is a single
 * Gaussian you control. Both divergences are computed numerically on a grid.
 * "Fit" buttons run a grid search so you can see mean-seeking vs mode-seeking.
 */
const XS = Array.from({ length: 401 }, (_, i) => -8 + i * 0.04);
const DX = 0.04;
const gauss = (x: number, mu: number, s: number) => Math.exp(-0.5 * ((x - mu) / s) ** 2) / (s * Math.sqrt(2 * Math.PI));

function density(sep: number) {
	return XS.map((x) => 0.5 * gauss(x, -sep, 0.8) + 0.5 * gauss(x, sep, 0.8));
}
function kl(a: number[], b: number[]) {
	let s = 0;
	for (let i = 0; i < a.length; i++) if (a[i] > 1e-12) s += a[i] * Math.log(a[i] / Math.max(b[i], 1e-300)) * DX;
	return s;
}

export default function KLFit({ caption }: { caption?: string }) {
	const [sep, setSep] = useState(2.5);
	const [mu, setMu] = useState(0);
	const [sigma, setSigma] = useState(1.5);
	const P = useMemo(() => density(sep), [sep]);
	const Q = useMemo(() => XS.map((x) => gauss(x, mu, sigma)), [mu, sigma]);
	const fwd = kl(P, Q);
	const rev = kl(Q, P);

	function fit(which: 'fwd' | 'rev') {
		let best = { m: 0, s: 1, v: Infinity };
		for (let m = -5; m <= 5; m += 0.1)
			for (let s = 0.3; s <= 5; s += 0.05) {
				const q = XS.map((x) => gauss(x, m, s));
				const v = which === 'fwd' ? kl(P, q) : kl(q, P);
				if (v < best.v) best = { m, s, v };
			}
		setMu(Number(best.m.toFixed(2)));
		setSigma(Number(best.s.toFixed(2)));
	}

	const W = 640;
	const H = 220;
	const ymax = Math.max(...P, ...Q) * 1.1;
	const sx = (x: number) => 20 + ((x + 8) / 16) * (W - 40);
	const sy = (y: number) => H - 24 - (y / ymax) * (H - 40);
	const path = (d: number[]) => d.map((y, i) => `${i ? 'L' : 'M'}${sx(XS[i]).toFixed(1)},${sy(y).toFixed(1)}`).join('');

	return (
		<figure className="viz not-content">
			<p className="viz-title">Fit one Gaussian Q to a two-peaked P</p>
			<div className="calc-inputs">
				<label className="field field-range">
					<span className="field-label">
						Distance between P's peaks <span className="num">{(2 * sep).toFixed(1)}</span>
					</span>
					<input type="range" min={0.5} max={4} step={0.1} value={sep} onChange={(e) => setSep(Number(e.target.value))} />
				</label>
				<label className="field field-range">
					<span className="field-label">
						Q mean μ <span className="num">{mu.toFixed(2)}</span>
					</span>
					<input type="range" min={-5} max={5} step={0.05} value={mu} onChange={(e) => setMu(Number(e.target.value))} />
				</label>
				<label className="field field-range">
					<span className="field-label">
						Q width σ <span className="num">{sigma.toFixed(2)}</span>
					</span>
					<input type="range" min={0.3} max={5} step={0.05} value={sigma} onChange={(e) => setSigma(Number(e.target.value))} />
				</label>
			</div>
			<div className="chip-group">
				<button type="button" className="btn" onClick={() => fit('fwd')}>
					Minimise forward KL(P‖Q)
				</button>
				<button type="button" className="btn" onClick={() => fit('rev')}>
					Minimise reverse KL(Q‖P)
				</button>
			</div>
			<svg viewBox={`0 0 ${W} ${H}`} className="fplot-svg" role="img" aria-label="P and Q densities">
				<line x1={20} x2={W - 20} y1={H - 24} y2={H - 24} className="fplot-axis" />
				<path d={path(P)} className="fplot-line" style={{ stroke: 'var(--fn-cat-2)' }} />
				<path d={path(Q)} className="fplot-line" style={{ stroke: 'var(--fn-cat-1)' }} />
				<text x={30} y={18} className="fplot-label" style={{ fill: 'var(--fn-cat-2)' }}>
					P (target)
				</text>
				<text x={110} y={18} className="fplot-label" style={{ fill: 'var(--fn-cat-1)' }}>
					Q (your Gaussian)
				</text>
			</svg>
			<dl className="calc-outputs">
				<div>
					<dt>Forward KL(P‖Q), mean-seeking</dt>
					<dd className="num">{fwd.toFixed(3)} nats</dd>
				</div>
				<div>
					<dt>Reverse KL(Q‖P), mode-seeking</dt>
					<dd className="num">{rev.toFixed(3)} nats</dd>
				</div>
			</dl>
			{caption && <p className="viz-caption">{caption}</p>}
		</figure>
	);
}
