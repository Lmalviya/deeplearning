import { useMemo, useState } from 'react';
import { gaussian, mulberry32 } from '../../lib/linalg';

/**
 * Quantization-level explorer. Draws 4,096 synthetic weights from N(0, 0.02²),
 * splits them into blocks, quantizes each block with the chosen scheme and
 * shows where the levels sit relative to the weight distribution, plus the
 * error of every scheme side by side.
 */
type Scheme = 'int8' | 'int4' | 'int4zp' | 'nf4';

/** The exact NF4 code book from the QLoRA paper / bitsandbytes (create_normal_map). */
export const NF4 = [
	-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635, -0.18477343022823334,
	-0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
	0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
];

const LABEL: Record<Scheme, string> = {
	int8: 'INT8 absmax',
	int4: 'INT4 absmax',
	int4zp: 'INT4 zero-point',
	nf4: 'NF4',
};

interface Props {
	schemes?: Scheme[];
	initial?: Scheme;
	caption?: string;
	title?: string;
	/** Show the outlier toggle. */
	outliers?: boolean;
}

function quantizeBlock(xs: number[], scheme: Scheme): { q: number[]; levels: number[] } {
	const absmax = Math.max(...xs.map(Math.abs)) || 1e-12;
	if (scheme === 'nf4') {
		const q = xs.map((x) => {
			const t = x / absmax;
			let best = NF4[0];
			for (const l of NF4) if (Math.abs(l - t) < Math.abs(best - t)) best = l;
			return best * absmax;
		});
		return { q, levels: NF4 };
	}
	if (scheme === 'int4zp') {
		const lo = Math.min(...xs);
		const hi = Math.max(...xs);
		const scale = (hi - lo) / 15 || 1e-12;
		const zp = Math.round(-lo / scale);
		const q = xs.map((x) => (Math.max(0, Math.min(15, Math.round(x / scale) + zp)) - zp) * scale);
		const levels = Array.from({ length: 16 }, (_, k) => ((k - zp) * scale) / absmax);
		return { q, levels };
	}
	const qmax = scheme === 'int8' ? 127 : 7;
	const q = xs.map((x) => (Math.round((x / absmax) * qmax) / qmax) * absmax);
	const levels = Array.from({ length: 2 * qmax + 1 }, (_, k) => (k - qmax) / qmax);
	return { q, levels };
}

export default function QuantViz({ schemes = ['int4', 'int4zp', 'nf4', 'int8'], initial = 'nf4', caption, title, outliers = true }: Props) {
	const [scheme, setScheme] = useState<Scheme>(initial);
	const [block, setBlock] = useState(64);
	const [withOutliers, setWithOutliers] = useState(false);

	const weights = useMemo(() => {
		const rand = mulberry32(42);
		const w = Array.from({ length: 4096 }, () => gaussian(rand) * 0.02);
		if (withOutliers) for (let k = 0; k < 8; k++) w[k * 509 + 17] = (k % 2 ? -1 : 1) * 0.02 * (12 + k);
		return w;
	}, [withOutliers]);

	const results = useMemo(() => {
		const out: Record<string, { mse: number; mae: number; zeroed: number; levelsBlock0: number[]; normalized: number[] }> = {};
		for (const s of schemes) {
			let se = 0;
			let ae = 0;
			let zeroed = 0;
			let levelsBlock0: number[] = [];
			const normalized: number[] = [];
			for (let b = 0; b < weights.length; b += block) {
				const xs = weights.slice(b, b + block);
				const { q, levels } = quantizeBlock(xs, s);
				if (b === 0) levelsBlock0 = levels;
				const absmax = Math.max(...xs.map(Math.abs)) || 1e-12;
				xs.forEach((x, k) => {
					se += (x - q[k]) ** 2;
					ae += Math.abs(x - q[k]);
					if (q[k] === 0 && x !== 0) zeroed++;
					normalized.push(x / absmax);
				});
			}
			out[s] = { mse: se / weights.length, mae: ae / weights.length, zeroed, levelsBlock0, normalized };
		}
		return out;
	}, [weights, block, schemes]);

	const cur = results[scheme];
	const bins = 64;
	const hist = new Array(bins).fill(0);
	cur.normalized.forEach((v) => {
		const k = Math.min(bins - 1, Math.max(0, Math.floor(((v + 1) / 2) * bins)));
		hist[k]++;
	});
	const hmax = Math.max(...hist);
	const W = 640;
	const H = 170;
	const X = (v: number) => 20 + ((v + 1) / 2) * (W - 40);
	const bitsPerWeight = (s: Scheme) => {
		const base = s === 'int8' ? 8 : 4;
		const overhead = s === 'int4zp' ? 32 + 8 : 32; // fp32 scale (+ zero point) per block
		return base + overhead / block;
	};
	const best = Math.min(...schemes.map((s) => results[s].mse));

	return (
		<figure className="viz quantviz not-content">
			{title && <figcaption className="viz-title">{title}</figcaption>}
			<div className="chip-group" role="group" aria-label="Quantization scheme">
				{schemes.map((s) => (
					<button key={s} type="button" className="chip" aria-pressed={scheme === s} onClick={() => setScheme(s)}>
						{LABEL[s]}
					</button>
				))}
			</div>
			<div className="calc-inputs">
				<label className="field">
					<span className="field-label">Block size (weights sharing one scale)</span>
					<select value={block} onChange={(e) => setBlock(Number(e.target.value))}>
						{[32, 64, 128, 256, 1024, 4096].map((b) => (
							<option key={b} value={b}>
								{b === 4096 ? '4096 (per-tensor)' : b}
							</option>
						))}
					</select>
				</label>
				{outliers && (
					<label className="toggle">
						<input type="checkbox" checked={withOutliers} onChange={(e) => setWithOutliers(e.target.checked)} />
						<span className="toggle-ui" aria-hidden="true" />
						Add 8 outlier weights (12–19σ)
					</label>
				)}
			</div>
			<svg viewBox={`0 0 ${W} ${H}`} className="fplot-svg" role="img" aria-label={`Histogram of block-normalised weights with ${LABEL[scheme]} levels`}>
				{hist.map((c, k) => (
					<rect
						key={k}
						x={X(-1 + (2 * k) / bins) + 0.5}
						width={(W - 40) / bins - 1}
						y={H - 28 - (c / hmax) * (H - 48)}
						height={(c / hmax) * (H - 48)}
						className="qv-bar"
					/>
				))}
				{cur.levelsBlock0
					.filter((l) => l >= -1.0001 && l <= 1.0001)
					.map((l, k) => (
						<line key={k} x1={X(l)} x2={X(l)} y1={12} y2={H - 28} className="qv-level" />
					))}
				<line x1={20} x2={W - 20} y1={H - 28} y2={H - 28} className="fplot-axis" />
				{[-1, -0.5, 0, 0.5, 1].map((t) => (
					<text key={t} x={X(t)} y={H - 10} textAnchor="middle" className="fplot-tick">
						{t}
					</text>
				))}
			</svg>
			<p className="viz-caption">
				Bars: weights divided by their block's absmax (so every block lives in [−1, 1]). Lines: the {cur.levelsBlock0.length} values{' '}
				{LABEL[scheme]} can store{scheme === 'int4zp' ? ' (for the first block; they shift per block)' : ''}. Good formats put more lines where the
				bars are tall.
			</p>
			<table className="qv-table">
				<thead>
					<tr>
						<th scope="col">Scheme</th>
						<th scope="col">Mean squared error</th>
						<th scope="col">Rel. to best</th>
						<th scope="col">Non-zero weights rounded to 0</th>
						<th scope="col">Bits / weight</th>
					</tr>
				</thead>
				<tbody>
					{schemes.map((s) => (
						<tr key={s} className={s === scheme ? 'is-current' : undefined}>
							<th scope="row">{LABEL[s]}</th>
							<td className="num">{results[s].mse.toExponential(2)}</td>
							<td className="num">{(results[s].mse / best).toFixed(2)}×</td>
							<td className="num">{results[s].zeroed.toLocaleString('en-US')}</td>
							<td className="num">{bitsPerWeight(s).toFixed(3)}</td>
						</tr>
					))}
				</tbody>
			</table>
			{caption && <p className="viz-caption">{caption}</p>}
		</figure>
	);
}
