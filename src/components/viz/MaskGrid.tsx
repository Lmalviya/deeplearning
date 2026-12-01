import { Fragment, useMemo, useState } from 'react';
import { compile } from './Calculator';

/**
 * n×n attention-pattern explorer. Each preset is an expression in
 * i (query), j (key), n (length), w (window) and g (extra knob) that returns
 * true/false (allowed) or a number (bias heatmap).
 *
 * <MaskGrid client:visible presets={[{ label: 'Causal', expr: 'j <= i' }, { label: 'Sliding window', expr: 'j <= i && i - j < w' }]} />
 */
interface Preset {
	label: string;
	expr: string;
	note?: string;
}
interface Props {
	presets: Preset[];
	n?: number;
	maxN?: number;
	w?: number;
	g?: number;
	wLabel?: string;
	gLabel?: string;
	showW?: boolean;
	showG?: boolean;
	tokens?: string[];
	caption?: string;
	title?: string;
}

export default function MaskGrid({
	presets,
	n: n0 = 12,
	maxN = 24,
	w: w0 = 3,
	g: g0 = 2,
	wLabel = 'Window w',
	gLabel = 'Extra',
	showW = true,
	showG = false,
	tokens,
	caption,
	title,
}: Props) {
	const [p, setP] = useState(0);
	const [n, setN] = useState(tokens ? tokens.length : n0);
	const [w, setW] = useState(w0);
	const [g, setG] = useState(g0);
	const [hover, setHover] = useState<[number, number] | null>(null);
	const fns = useMemo(() => presets.map((x) => compile(x.expr, ['i', 'j', 'n', 'w', 'g'])), [presets]);
	const cells = useMemo(() => {
		const out: number[][] = [];
		for (let i = 0; i < n; i++) {
			out.push([]);
			for (let j = 0; j < n; j++) {
				const v = fns[p]([i, j, n, w, g]);
				out[i].push(typeof v === 'boolean' ? (v ? 1 : 0) : Number(v));
			}
		}
		return out;
	}, [fns, p, n, w, g]);
	const flat = cells.flat().filter(Number.isFinite);
	const isBool = flat.every((v) => v === 0 || v === 1);
	const lo = Math.min(...flat);
	const hi = Math.max(...flat);
	const allowed = flat.filter((v) => (isBool ? v === 1 : v > -1e8)).length;
	const causalCount = (n * (n + 1)) / 2;
	const size = Math.max(10, Math.min(26, Math.floor(420 / n)));
	const label = (k: number) => (tokens ? tokens[k] : String(k));

	return (
		<figure className="viz maskgrid not-content">
			{title && <figcaption className="viz-title">{title}</figcaption>}
			<div className="chip-group" role="group" aria-label="Pattern">
				{presets.map((x, k) => (
					<button key={x.label} type="button" className="chip" aria-pressed={p === k} onClick={() => setP(k)}>
						{x.label}
					</button>
				))}
			</div>
			<div className="calc-inputs">
				{!tokens && (
					<label className="field field-range">
						<span className="field-label">
							Sequence length n <span className="num">{n}</span>
						</span>
						<input type="range" min={4} max={maxN} value={n} onChange={(e) => setN(Number(e.target.value))} />
					</label>
				)}
				{showW && (
					<label className="field field-range">
						<span className="field-label">
							{wLabel} <span className="num">{w}</span>
						</span>
						<input type="range" min={1} max={Math.max(2, n)} value={w} onChange={(e) => setW(Number(e.target.value))} />
					</label>
				)}
				{showG && (
					<label className="field field-range">
						<span className="field-label">
							{gLabel} <span className="num">{g}</span>
						</span>
						<input type="range" min={0} max={Math.max(1, Math.floor(n / 2))} value={g} onChange={(e) => setG(Number(e.target.value))} />
					</label>
				)}
			</div>
			<div className="mg-wrap">
				<div className="mg-grid" style={{ gridTemplateColumns: `auto repeat(${n}, ${size}px)` }} role="img" aria-label={`${presets[p].label} pattern for ${n} tokens`}>
					<span />
					{cells[0]?.map((_, j) => (
						<span key={'c' + j} className={`mg-axis${hover?.[1] === j ? ' is-on' : ''}`}>
							{label(j)}
						</span>
					))}
					{cells.map((row, i) => (
						<Fragment key={'row' + i}>
							<span key={'r' + i} className={`mg-axis mg-row${hover?.[0] === i ? ' is-on' : ''}`}>
								{label(i)}
							</span>
							{row.map((v, j) => {
								const t = isBool ? v : hi > lo ? (v - lo) / (hi - lo) : 1;
								return (
									<span
										key={i + '-' + j}
										className="mg-cell"
										onPointerEnter={() => setHover([i, j])}
										onPointerLeave={() => setHover(null)}
										style={{
											width: size,
											height: size,
											background:
												isBool && v === 0
													? 'var(--fn-heat-base)'
													: `color-mix(in oklab, var(--fn-heat) ${Math.round(25 + t * 75)}%, var(--fn-heat-base))`,
										}}
									/>
								);
							})}
						</Fragment>
					))}
				</div>
			</div>
			<p className="mg-readout num">
				{hover
					? `query ${label(hover[0])} → key ${label(hover[1])}: ${isBool ? (cells[hover[0]][hover[1]] ? 'allowed' : 'blocked') : Number(cells[hover[0]][hover[1]].toPrecision(3))}`
					: isBool
						? `${allowed} of ${n * n} pairs computed (${((allowed / (n * n)) * 100).toFixed(0)}% of full, ${((allowed / causalCount) * 100).toFixed(0)}% of causal)`
						: 'Hover a cell to read its value. Brighter = larger.'}
			</p>
			{presets[p].note && <p className="viz-caption">{presets[p].note}</p>}
			{caption && <p className="viz-caption">{caption}</p>}
		</figure>
	);
}
