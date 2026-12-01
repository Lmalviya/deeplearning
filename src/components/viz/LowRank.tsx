import { useMemo, useState } from 'react';
import { gaussian, mulberry32 } from '../../lib/linalg';

/**
 * Rank-k approximation with the SVD. A 24×24 matrix (a smooth "weight update"
 * that is mostly low-rank plus a little noise, or a picture) is reconstructed
 * from its top-k singular triplets. Shows the energy captured, the error and the
 * parameter count k(m+n) against m·n — the LoRA trade-off in one slider.
 */
type Matrix = number[][];

/** One-sided Jacobi SVD for small dense matrices. Returns U, singular values, V (columns). */
export function svd(A: Matrix): { U: Matrix; s: number[]; V: Matrix } {
	const m = A.length;
	const n = A[0].length;
	const U = A.map((r) => [...r]);
	const V: Matrix = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
	for (let sweep = 0; sweep < 60; sweep++) {
		let off = 0;
		for (let p = 0; p < n - 1; p++)
			for (let q = p + 1; q < n; q++) {
				let alpha = 0;
				let beta = 0;
				let gamma = 0;
				for (let i = 0; i < m; i++) {
					alpha += U[i][p] ** 2;
					beta += U[i][q] ** 2;
					gamma += U[i][p] * U[i][q];
				}
				off = Math.max(off, Math.abs(gamma) / Math.sqrt(alpha * beta || 1));
				if (Math.abs(gamma) < 1e-12) continue;
				const zeta = (beta - alpha) / (2 * gamma);
				const t = Math.sign(zeta || 1) / (Math.abs(zeta) + Math.sqrt(1 + zeta * zeta));
				const c = 1 / Math.sqrt(1 + t * t);
				const s = c * t;
				for (let i = 0; i < m; i++) {
					const up = U[i][p];
					U[i][p] = c * up - s * U[i][q];
					U[i][q] = s * up + c * U[i][q];
				}
				for (let i = 0; i < n; i++) {
					const vp = V[i][p];
					V[i][p] = c * vp - s * V[i][q];
					V[i][q] = s * vp + c * V[i][q];
				}
			}
		if (off < 1e-10) break;
	}
	const s = Array.from({ length: n }, (_, j) => Math.sqrt(U.reduce((a, r) => a + r[j] ** 2, 0)));
	const order = s.map((v, i) => [v, i] as const).sort((a, b) => b[0] - a[0]).map((x) => x[1]);
	return {
		U: U.map((r) => order.map((j) => (s[j] > 1e-12 ? r[j] / s[j] : 0))),
		s: order.map((j) => s[j]),
		V: V.map((r) => order.map((j) => r[j])),
	};
}

const N = 24;

function makeMatrix(kind: 'update' | 'picture' | 'random'): Matrix {
	const rand = mulberry32(7);
	if (kind === 'random') return Array.from({ length: N }, () => Array.from({ length: N }, () => gaussian(rand)));
	if (kind === 'picture') {
		// A simple face: circle, two eyes, a smile.
		return Array.from({ length: N }, (_, i) =>
			Array.from({ length: N }, (_, j) => {
				const y = (i - 11.5) / 11;
				const x = (j - 11.5) / 11;
				const r = Math.hypot(x, y);
				let v = r < 0.95 ? 0.6 : 0;
				if (Math.hypot(x + 0.35, y + 0.3) < 0.13 || Math.hypot(x - 0.35, y + 0.3) < 0.13) v = 0;
				if (Math.abs(Math.hypot(x, y - 0.05) - 0.5) < 0.07 && y > 0.15) v = 0;
				return v;
			}),
		);
	}
	// "Weight update": a sum of 3 smooth rank-1 patterns plus small noise.
	const vec = (f: (t: number) => number) => Array.from({ length: N }, (_, i) => f(i / (N - 1)));
	const parts = [
		[vec((t) => Math.sin(Math.PI * t)), vec((t) => Math.cos(2 * t)), 2.0],
		[vec((t) => t - 0.5), vec((t) => Math.sin(3 * Math.PI * t)), 1.1],
		[vec((t) => Math.cos(5 * t)), vec((t) => (t > 0.5 ? 1 : -0.4)), 0.6],
	] as const;
	return Array.from({ length: N }, (_, i) =>
		Array.from({ length: N }, (_, j) => parts.reduce((a, [u, v, s]) => a + s * u[i] * v[j], 0) + gaussian(rand) * 0.03),
	);
}

function Heat({ M, lo, hi, label }: { M: Matrix; lo: number; hi: number; label: string }) {
	const c = 7;
	return (
		<figure className="lr-heat">
			<svg viewBox={`0 0 ${N * c} ${N * c}`} role="img" aria-label={label}>
				{M.map((row, i) =>
					row.map((v, j) => {
						const t = (v - lo) / (hi - lo || 1);
						return (
							<rect
								key={i * N + j}
								x={j * c}
								y={i * c}
								width={c}
								height={c}
								style={{ fill: `color-mix(in oklab, var(--fn-heat) ${Math.round(Math.max(0, Math.min(1, t)) * 100)}%, var(--fn-heat-base))` }}
							/>
						);
					}),
				)}
			</svg>
			<figcaption>{label}</figcaption>
		</figure>
	);
}

export default function LowRank({ initial = 'update', caption, title }: { initial?: 'update' | 'picture' | 'random'; caption?: string; title?: string }) {
	const [kind, setKind] = useState<'update' | 'picture' | 'random'>(initial);
	const [k, setK] = useState(2);
	const A = useMemo(() => makeMatrix(kind), [kind]);
	const dec = useMemo(() => svd(A), [A]);
	const approx = useMemo(
		() => A.map((_, i) => A[0].map((_, j) => dec.s.slice(0, k).reduce((acc, s, r) => acc + s * dec.U[i][r] * dec.V[j][r], 0))),
		[A, dec, k],
	);
	const flat = A.flat();
	const lo = Math.min(...flat);
	const hi = Math.max(...flat);
	const total = dec.s.reduce((a, s) => a + s * s, 0);
	const kept = dec.s.slice(0, k).reduce((a, s) => a + s * s, 0);
	const err = Math.sqrt(A.reduce((a, r, i) => a + r.reduce((b, v, j) => b + (v - approx[i][j]) ** 2, 0), 0) / total);
	const smax = dec.s[0];

	return (
		<figure className="viz lowrank not-content">
			{title && <figcaption className="viz-title">{title}</figcaption>}
			<div className="chip-group" role="group" aria-label="Matrix">
				{(
					[
						['update', 'Fine-tuning update ΔW'],
						['picture', 'Picture'],
						['random', 'Random noise'],
					] as const
				).map(([id, label]) => (
					<button key={id} type="button" className="chip" aria-pressed={kind === id} onClick={() => setKind(id)}>
						{label}
					</button>
				))}
			</div>
			<label className="field field-range">
				<span className="field-label">
					Rank k <span className="num">{k}</span>
				</span>
				<input type="range" min={1} max={N} value={k} onChange={(e) => setK(Number(e.target.value))} />
			</label>
			<div className="lr-row">
				<Heat M={A} lo={lo} hi={hi} label="Original (24 × 24)" />
				<Heat M={approx} lo={lo} hi={hi} label={`Rank-${k} reconstruction`} />
				<figure className="lr-spectrum">
					<svg viewBox="0 0 168 168" role="img" aria-label="Singular values, largest first">
						{dec.s.map((s, i) => (
							<rect
								key={i}
								x={i * 7}
								y={160 - (s / smax) * 150}
								width={6}
								height={(s / smax) * 150}
								className={i < k ? 'lr-kept' : 'lr-dropped'}
							/>
						))}
					</svg>
					<figcaption>Singular values σᵢ (kept in colour)</figcaption>
				</figure>
			</div>
			<dl className="calc-outputs">
				<div>
					<dt>Energy kept Σσ²</dt>
					<dd className="num">{((kept / total) * 100).toFixed(1)}%</dd>
				</div>
				<div>
					<dt>Relative error</dt>
					<dd className="num">{(err * 100).toFixed(1)}%</dd>
				</div>
				<div className="is-main">
					<dt>Numbers stored: k(m+n) vs m·n</dt>
					<dd className="num">
						{k * 2 * N} vs {N * N} ({((k * 2 * N * 100) / (N * N)).toFixed(0)}%)
					</dd>
				</div>
			</dl>
			{caption && <p className="viz-caption">{caption}</p>}
		</figure>
	);
}
