import { Fragment, useState } from 'react';

/**
 * Which values share one mean/variance? A [B, C, S] tensor (batch, channels/features,
 * spatial positions or tokens) drawn as B blocks of C×S cells. Pick a normalization,
 * click any cell, and every cell normalised together with it lights up.
 */
type Kind = 'batch' | 'layer' | 'instance' | 'group' | 'rms';
const LABEL: Record<Kind, string> = {
	batch: 'BatchNorm',
	layer: 'LayerNorm',
	rms: 'RMSNorm',
	instance: 'InstanceNorm',
	group: 'GroupNorm',
};
const NOTE: Record<Kind, string> = {
	batch: 'One statistic per channel, shared across every sample and position in the batch.',
	layer: 'For sequences: one statistic per token, over its features. (For images, per sample over all channels and positions.)',
	rms: 'Same grouping as LayerNorm, but only the RMS is computed: no mean, no shift.',
	instance: 'One statistic per sample per channel, over spatial positions only.',
	group: 'Channels split into G groups; one statistic per sample per group, over its channels and positions.',
};

interface Props {
	kinds?: Kind[];
	initial?: Kind;
	mode?: 'sequence' | 'image';
	caption?: string;
}

export default function NormAxes({ kinds = ['batch', 'layer', 'instance', 'group'], initial = 'batch', mode = 'image', caption }: Props) {
	const B = 3;
	const C = 6;
	const S = 5;
	const [kind, setKind] = useState<Kind>(initial);
	const [G, setG] = useState(2);
	const [sel, setSel] = useState<[number, number, number]>([0, 1, 2]);
	const [sb, sc, ss] = sel;
	const together = (b: number, c: number, s: number) => {
		switch (kind) {
			case 'batch':
				return c === sc;
			case 'layer':
			case 'rms':
				return mode === 'sequence' ? b === sb && s === ss : b === sb;
			case 'instance':
				return b === sb && c === sc;
			case 'group':
				return b === sb && Math.floor(c / (C / G)) === Math.floor(sc / (C / G));
		}
	};
	let count = 0;
	for (let b = 0; b < B; b++) for (let c = 0; c < C; c++) for (let s = 0; s < S; s++) if (together(b, c, s)) count++;

	return (
		<figure className="viz normaxes not-content">
			<p className="viz-title">Which values share one set of statistics?</p>
			<div className="chip-group" role="group" aria-label="Normalization type">
				{kinds.map((k) => (
					<button key={k} type="button" className="chip" aria-pressed={kind === k} onClick={() => setKind(k)}>
						{LABEL[k]}
					</button>
				))}
			</div>
			{kind === 'group' && (
				<label className="field field-range">
					<span className="field-label">
						Groups G <span className="num">{G}</span> {G === 1 ? '(= LayerNorm)' : G === C ? '(= InstanceNorm)' : ''}
					</span>
					<input type="range" min={0} max={3} step={1} value={[1, 2, 3, 6].indexOf(G)} onChange={(e) => setG([1, 2, 3, 6][Number(e.target.value)])} />
				</label>
			)}
			<div className="na-blocks">
				{Array.from({ length: B }, (_, b) => (
					<div key={b} className="na-block">
						<span className="na-title">Sample {b + 1}</span>
						<div className="na-grid" style={{ gridTemplateColumns: `auto repeat(${S}, 1.4rem)` }}>
							<span />
							{Array.from({ length: S }, (_, s) => (
								<span key={s} className="mg-axis">
									{mode === 'sequence' ? `t${s + 1}` : s + 1}
								</span>
							))}
							{Array.from({ length: C }, (_, c) => (
								<Fragment key={c}>
									<span className="mg-axis mg-row">{mode === 'sequence' ? `f${c + 1}` : `c${c + 1}`}</span>
									{Array.from({ length: S }, (_, s) => {
										const on = together(b, c, s);
										const picked = b === sb && c === sc && s === ss;
										return (
											<button
												key={s}
												type="button"
												className={`na-cell${on ? ' is-on' : ''}${picked ? ' is-picked' : ''}`}
												aria-label={`sample ${b + 1}, ${mode === 'sequence' ? 'feature' : 'channel'} ${c + 1}, ${mode === 'sequence' ? 'token' : 'position'} ${s + 1}`}
												onClick={() => setSel([b, c, s])}
											/>
										);
									})}
								</Fragment>
							))}
						</div>
					</div>
				))}
			</div>
			<p className="mg-readout">
				<strong>{LABEL[kind]}:</strong> {count} values share the clicked cell's mean/variance. {NOTE[kind]}
			</p>
			{caption && <p className="viz-caption">{caption}</p>}
		</figure>
	);
}
