/** Animations for "Shrinking the KV Cache" (KV cache, MQA, GQA). Labels and numbers come from the note's own figures. */
import FigurePlayer, { type FigureProps } from './FigurePlayer';
import { mlaScenes } from './Lesson3Mla';
import { Arr, Bar, Box, Cells, G, Num, Panel, T, hue, type Hue, type Scene } from './kit';

/* 1 ── steps 2, 3 and 4 without a cache ──────────────────────────────────── */
const C0 = 32;
const noCache: Scene = {
	w: 940,
	h: 330,
	dur: 3.4,
	caps: [
		'**Step 2:** input $x_1 \\dots x_2$, predict $x_3$',
		'**Step 3:** input $x_1 \\dots x_3$, predict $x_4$',
		'**Step 4:** input $x_1 \\dots x_4$, predict $x_5$',
		'Orange: new at this step, needed for the prediction',
		'Blue: needed for the prediction, but already computed at an earlier step',
		'Light grey: not needed for the prediction (and also already computed)',
		'Only the last output row is used to predict the next token',
	],
	draw: (s) => {
		const focus = s === 3 ? 'new' : s === 4 ? 'old' : s === 5 ? 'no' : '';
		const cell = (x: number, y: number, kind: 'new' | 'old' | 'no' | 'mask', t = '') => {
			const c: Hue = kind === 'new' ? 'orange' : kind === 'old' ? 'blue' : 'grey';
			return (
				<g key={`${x}-${y}`} className="fk-g" style={{ opacity: !focus || focus === kind ? 1 : 0.2 }}>
					<rect className="fk-box" x={x + 1} y={y + 1} width={C0 - 2} height={C0 - 2} rx={3} fill={kind === 'mask' ? 'url(#fk-hatch)' : `color-mix(in oklab, ${hue(c)} ${kind === 'no' ? 8 : 26}%, var(--fn-surface))`} stroke={hue(c)} strokeWidth={kind === 'new' || kind === 'old' ? 2 : 1} strokeOpacity={kind === 'mask' ? 0.35 : 1} />
					{t && (
						<T x={x + C0 / 2} y={y + C0 / 2} math c={kind === 'no' ? 'muted' : 'text'}>
							{t}
						</T>
					)}
				</g>
			);
		};
		const X0 = [8, 288, 600];
		const legend: ['new' | 'old' | 'no' | 'mask', string][] = [
			['new', 'new at this step, needed for the prediction'],
			['old', 'needed for the prediction, but already computed at an earlier step'],
			['no', 'not needed for the prediction (and also already computed)'],
			['mask', 'masked (causal)'],
		];
		return (
			<>
				{[2, 3, 4].map((n, p) => {
					const x = X0[p];
					const kx = x + C0 + 8;
					const vx = kx + n * C0 + 8;
					const ox = vx + C0 + 8;
					const top = 74;
					const rows = [...Array(n).keys()];
					return (
						<G key={n} o={s >= p}>
							<T x={x} y={14} a="start" b size={16}>
								{`step ${n}: input x_1 … x_${n}`}
							</T>
							{rows.map((i) => {
								const last = i === n - 1;
								const y = top + i * C0;
								return (
									<g key={i}>
										{cell(kx + i * C0, 34, last ? 'new' : 'old', `k_${i + 1}`)}
										{cell(x, y, last ? 'new' : 'no', `q_${i + 1}`)}
										{rows.map((j) => cell(kx + j * C0, y, j > i ? 'mask' : last ? 'new' : 'no'))}
										{cell(vx, y, last ? 'new' : 'old', `v_${i + 1}`)}
										{cell(ox, y, last ? 'new' : 'no', `o_${i + 1}`)}
									</g>
								);
							})}
							<Arr p={[ox + C0 + 2, top + (n - 0.5) * C0, ox + C0 + 28, top + (n - 0.5) * C0]} c="orange" on={s >= p} flow={s === p || s === 6} />
							<T x={ox + C0 + 32} y={top + (n - 0.5) * C0} a="start" c="orange" size={14}>
								{`predict\nx_${n + 1}`}
							</T>
							<T x={kx + (n * C0) / 2} y={top + n * C0 + 12} c="muted" size={13}>
								scores
							</T>
							<T x={vx + C0 / 2} y={top + n * C0 + 12} c="muted" size={13}>
								V
							</T>
							<T x={ox + C0 / 2} y={top + n * C0 + 12} c="muted" size={13}>
								out
							</T>
						</G>
					);
				})}
				{legend.map(([k, t], i) => (
					<g key={k} transform={`translate(${i % 2 ? 420 : 8}, ${250 + Math.floor(i / 2) * 38}) scale(0.8)`}>
						{cell(0, 0, k)}
						<T x={42} y={16} a="start" size={17}>
							{t}
						</T>
					</g>
				))}
			</>
		);
	},
};

/* 2 ── one decode step with a cache ──────────────────────────────────────── */
const W5 = [0.05, 0.3, 0.1, 0.15, 0.4];
const decodeStep: Scene = {
	w: 920,
	h: 430,
	dur: 3.4,
	caps: [
		'Blue: old keys and values, stored at earlier steps and read from the cache. Orange: new at this step',
		'**1** project only the new token: three vector × matrix products give $q_T, k_T, v_T$',
		'**2** append $k_T$ and $v_T$ to the caches; the old keys and values (blue) are not recomputed',
		'**3** compare $q_T$ with every key, old and new: $s_j = q_T \\cdot k_j / \\sqrt{d_k}$',
		'**4** softmax turns the scores into weights (illustrative values)',
		'**5** weighted sum of every value, old and new, gives the output $o_T$',
	],
	draw: (s) => {
		const cx = (j: number) => 486 + j * 56;
		const rows = [
			{ y: 60, w: 'W_K', t: 'k_T' },
			{ y: 150, w: 'W_Q', t: 'q_T' },
			{ y: 350, w: 'W_V', t: 'v_T' },
		];
		return (
			<>
				<Box x={52} y={150} w={92} h={48} c="orange" math hot={s <= 1}>
					{'x_T\nnew token'}
				</Box>
				{rows.map((r) => (
					<g key={r.w}>
						<Arr p={[100, 150, 160, r.y]} on={s >= 1} flow={s === 1} />
						<Box x={200} y={r.y} w={76} h={50} math size={15}>
							{`${r.w}\nd × d_k`}
						</Box>
						<Arr p={[240, r.y, 284, r.y]} c="orange" on={s >= 1} d={0.4} />
						<G o={s >= 1} d={0.7}>
							<Box x={308} y={r.y} w={44} h={44} c="orange" math>
								{r.t}
							</Box>
						</G>
					</g>
				))}
				<G o={s >= 1}>
					<Num x={128} y={92} n="1" c="orange" hot={s === 1} />
				</G>
				<T x={450} y={60} a="end" b>
					K cache
				</T>
				<T x={450} y={350} a="end" b>
					V cache
				</T>
				{[0, 1, 2, 3, 4].map((j) => (
					<g key={j}>
						<G o={j < 4 || s >= 2} d={0.6}>
							<Box x={cx(j)} y={60} w={46} h={44} c={j < 4 ? 'blue' : 'orange'} math>
								{`k_${j < 4 ? j + 1 : 'T'}`}
							</Box>
							<Box x={cx(j)} y={350} w={46} h={44} c={j < 4 ? 'blue' : 'orange'} math>
								{`v_${j < 4 ? j + 1 : 'T'}`}
							</Box>
						</G>
						<Arr p={[cx(j), 84, cx(j), 126]} c="blue" w={1.6} dash on={s >= 3} />
						<G o={s >= 3} d={0.4 + j * 0.12}>
							<Box x={cx(j)} y={150} w={46} h={44} c="orange" math>
								{`s_${j < 4 ? j + 1 : 'T'}`}
							</Box>
						</G>
						<Bar x={cx(j) - 16} y={254} w={32} h={W5[j] * 120 + 6} up c="violet" on={s >= 4} d={j * 0.1} />
						<G o={s >= 4} d={0.4}>
							<T x={cx(j)} y={266} c="muted" size={13}>
								{W5[j].toFixed(2)}
							</T>
						</G>
						<Arr p={[cx(j), 280, cx(j), 326]} c="violet" w={1.6} dash on={s >= 5} />
					</g>
				))}
				<Arr p={[332, 50, cx(4), 36]} bend={24} c="orange" on={s >= 2} flow={s === 2} />
				<Arr p={[332, 360, cx(4), 374]} bend={-24} c="orange" on={s >= 2} flow={s === 2} />
				<G o={s >= 2}>
					<Num x={400} y={22} n="2" c="orange" hot={s === 2} />
					<T x={742} y={48} a="start" c="orange" size={14}>
						append
					</T>
					<T x={742} y={386} a="start" c="orange" size={14}>
						append
					</T>
				</G>
				<Arr p={[332, 150, 460, 150]} c="violet" on={s >= 3} flow={s === 3} />
				<G o={s >= 3}>
					<T x={396} y={134} c="violet" math>
						{'q_T · k_j'}
					</T>
					<Num x={396} y={172} n="3" c="violet" hot={s === 3} />
				</G>
				<G o={s >= 4}>
					<Num x={344} y={238} n="4" c="violet" hot={s === 4} />
					<T x={450} y={238} a="end" c="violet" size={14}>
						{'softmax\nweights a_j'}
					</T>
				</G>
				<Arr p={[736, 350, 804, 350]} c="green" on={s >= 5} d={0.5} flow={s === 5} />
				<G o={s >= 5} d={0.6}>
					<Num x={770} y={300} n="5" c="green" hot={s === 5} />
					<T x={770} y={328} c="green" math>
						{'Σ_j a_jv_j'}
					</T>
					<Box x={852} y={350} w={88} h={46} c="green" math size={18}>
						{'o_T'}
					</Box>
				</G>
				<Arr p={[852, 324, 852, 284]} c="green" on={s >= 5} d={1} />
				<G o={s >= 5} d={1.2}>
					<T x={852} y={266} c="green">
						{'predict x_{T+1}'}
					</T>
				</G>
			</>
		);
	},
};

/* 3 ── one cache per layer ───────────────────────────────────────────────── */
const layers: Scene = {
	w: 860,
	h: 490,
	dur: 2.6,
	caps: [
		'Only the new token $x_4$ enters. Grey: stored when tokens 1–3 were generated, never recomputed',
		'Layer 1: $h_4^{(0)} W_K,\\ h_4^{(0)} W_V$: append',
		"Layer 1: attend over this layer's cache",
		'Layer 2: $h_4^{(1)} W_K,\\ h_4^{(1)} W_V$: append',
		"Layer 2: attend over this layer's cache",
		'Layer 3: $h_4^{(2)} W_K,\\ h_4^{(2)} W_V$: append',
		"Layer 3: attend over this layer's cache",
		'logits → predict $x_5$. One cache per layer; only the new token is processed',
	],
	draw: (s) => {
		const hy = (l: number) => 446 - l * 137;
		return (
			<>
				{[0, 1, 2].map((l) => {
					const ap = s >= 1 + l * 2;
					const at = s >= 2 + l * 2;
					const py = hy(l) - 118;
					return (
						<g key={l}>
							<Panel x={210} y={py} w={636} h={94} hot={s === 1 + l * 2 || s === 2 + l * 2} />
							<T x={226} y={py + 18} a="start" b>
								{`layer ${l + 1}`}
							</T>
							{['K', 'V'].map((n, r) => (
								<g key={n}>
									<T x={388} y={py + 26 + r * 42} a="end" c="muted">
										{`${n} cache`}
									</T>
									{[1, 2, 3, 4].map((j) => (
										<G key={j} o={j < 4 || ap} d={0.5}>
											<Box x={382 + j * 42} y={py + 26 + r * 42} w={40} h={36} c={j < 4 ? 'grey' : 'orange'} math size={14}>
												{`${n.toLowerCase()}_${j}^{(${l + 1})}`}
											</Box>
										</G>
									))}
								</g>
							))}
							{l === 0 && (
								<T x={590} y={py + 47} a="start" c="muted" size={13}>
									{'grey: stored when tokens 1–3\nwere generated, never recomputed'}
								</T>
							)}
							<Arr p={[126, hy(l) - 12, 550, hy(l) - 12]} head={false} c="orange" on={ap} flow={s === 1 + l * 2} />
							<Arr p={[550, hy(l) - 12, 550, hy(l) - 31]} c="orange" on={ap} d={0.3} />
							<G o={ap}>
								<T x={300} y={hy(l) + 5} c="orange" size={14} math>
									{`h_4^{(${l})}W_K, h_4^{(${l})}W_V: append`}
								</T>
							</G>
							<Arr p={[80, hy(l) - 22, 80, hy(l + 1) + 22]} c="orange" on={at} flow={s === 2 + l * 2} />
							<G o={at}>
								<T x={92} y={hy(l) - 68} a="start" c="muted" size={13}>
									{"attend over\nthis layer's\ncache"}
								</T>
							</G>
						</g>
					);
				})}
				{[0, 1, 2, 3].map((l) => (
					<G key={l} o={s >= l * 2} d={l ? 0.5 : 0}>
						<Box x={80} y={hy(l)} w={86} h={38} c={l < 3 ? 'orange' : 'green'} math>
							{`h_4^{(${l})}`}
						</Box>
					</G>
				))}
				<T x={100} y={478} c="muted" size={13}>
					{'new token x_4 (embedding)'}
				</T>
				<Arr p={[126, hy(3), 196, hy(3)]} c="green" on={s >= 7} flow={s === 7} />
				<G o={s >= 7} d={0.4}>
					<T x={206} y={hy(3) - 6} a="start" c="green" b>
						{'logits → predict x_5'}
					</T>
				</G>
			</>
		);
	},
};

/* 4 ── prefill and decode, the same four steps ───────────────────────────── */
const prefillDecode: Scene = {
	w: 920,
	h: 540,
	dur: 3.2,
	caps: [
		'**Prefill: all prompt tokens in one pass.** Matrix × matrix: each weight loaded once, used for all $P$ tokens. ① $Q = XW_Q,\\ K = XW_K,\\ V = XW_V$',
		'Prefill ② the cache was empty; now it holds all $P$ tokens',
		'Prefill ③ $S = QK^\\top/\\sqrt{d_k}$ + mask, $P \\times P$',
		'Prefill ④ $O = \\text{softmax}(S)\\,V$; the last row predicts the first new token $x_{P+1}$',
		'**Decode: one token per step, repeated.** Vector × matrix: each weight loaded once, used for 1 token. ① $q_T = x_T W_Q, \\dots$',
		'Decode ② blue: stored, read again; orange: appended now',
		'Decode ③ $s = q_T K_{\\text{cache}}^\\top/\\sqrt{d_k}$, $1 \\times T$: the whole cache is read',
		'Decode ④ $o_T = \\text{softmax}(s)\\,V_{\\text{cache}}$ gives the next token $x_{T+1}$: the input of the next step',
	],
	draw: (s) => {
		const ws = (y: number, on: boolean) =>
			['W_Q', 'W_K', 'W_V'].map((n, i) => (
				<Box key={n} x={134} y={y + (i - 1) * 30} w={44} h={25} math size={14} hot={on}>
					{n}
				</Box>
			));
		const d = s >= 4;
		return (
			<>
				<T x={10} y={14} a="start" b size={17}>
					Prefill: all prompt tokens in one pass
				</T>
				<T x={10} y={36} a="start" c="orange" size={13}>
					matrix × matrix: each weight loaded once, used for all P tokens
				</T>
				<Cells x={20} y={78} rows={6} cols={1} cw={56} ch={24} c="orange" t={(i) => ['x_1', 'x_2', 'x_3', '⋮', '', 'x_P'][i]} />
				<T x={48} y={242} c="muted" size={13} math>
					{'prompt X\nP × d'}
				</T>
				<Arr p={[80, 150, 108, 150]} />
				{ws(150, s === 0)}
				<Arr p={[160, 150, 190, 150]} c="orange" flow={s === 0} />
				<Num x={175} y={112} n="1" c="orange" hot={s === 0} />
				{['Q', 'K', 'V'].map((n, i) => (
					<g key={n}>
						<T x={214 + i * 42} y={62} b>
							{n}
						</T>
						<Cells x={196 + i * 42} y={78} rows={6} cols={1} cw={36} ch={24} c="orange" d={(r) => r * 0.05} />
					</g>
				))}
				<T x={256} y={242} c="muted" size={13} math>
					{'(P × d)(d × d_k)'}
				</T>
				<Arr p={[320, 150, 370, 150]} c="orange" on={s >= 1} flow={s === 1} />
				<G o={s >= 1}>
					<Num x={344} y={112} n="2" c="orange" hot={s === 1} />
					<T x={344} y={168} c="orange" size={13}>
						K, V
					</T>
				</G>
				<T x={418} y={62} b>
					KV cache
				</T>
				{[0, 1].map((i) => (
					<g key={i}>
						<Panel x={376 + i * 44} y={78} w={38} h={144} dash />
						<Cells x={376 + i * 44} y={78} rows={6} cols={1} cw={38} ch={24} c="orange" o={() => (s >= 1 ? 1 : 0)} d={(r) => 0.4 + r * 0.08} />
						<T x={395 + i * 44} y={234} size={13}>
							{'KV'[i]}
						</T>
					</g>
				))}
				<Arr p={[464, 150, 508, 150]} c="violet" on={s >= 2} flow={s === 2} />
				<G o={s >= 2} d={0.3}>
					<Num x={486} y={112} n="3" c="violet" hot={s === 2} />
					<T x={588} y={62} b>
						scores
					</T>
					<Cells x={516} y={78} rows={6} cols={6} cw={24} c="violet" cc={(i, j) => (j > i ? 'grey' : 'violet')} v={(i, j) => (j > i ? 4 : 28)} o={(i, j) => (j > i ? 0.45 : 1)} />
					<T x={588} y={242} c="muted" size={13} math>
						{'QK^⊤/√d_k + mask\nP × P'}
					</T>
				</G>
				<Arr p={[664, 150, 712, 150]} c="green" on={s >= 3} flow={s === 3} />
				<G o={s >= 3} d={0.3}>
					<Num x={688} y={112} n="4" c="green" hot={s === 3} />
					<T x={740} y={62} b>
						out
					</T>
					<Cells x={720} y={78} rows={6} cols={1} cw={40} ch={24} c="green" t={(i) => (i === 5 ? 'o_P' : '')} />
				</G>
				<Arr p={[764, 210, 796, 210]} c="green" on={s >= 3} d={0.6} />
				<G o={s >= 3} d={0.9}>
					<T x={802} y={210} a="start" c="green" size={14}>
						{'first new\ntoken x_{P+1}'}
					</T>
				</G>
				<line x1={10} y1={272} x2={910} y2={272} stroke="var(--fn-border)" />
				<G o={d ? 1 : 0.25}>
					<T x={10} y={292} a="start" b size={17}>
						Decode: one token per step, repeated
					</T>
					<T x={10} y={314} a="start" c="blue" size={13}>
						vector × matrix: each weight loaded once, used for 1 token; the whole cache is read
					</T>
					<Cells x={20} y={410} rows={1} cols={1} cw={56} ch={24} c="orange" t={() => 'x_T'} />
					<T x={48} y={452} c="muted" size={13}>
						{'one token\n1 × d'}
					</T>
					{ws(422, s === 4)}
				</G>
				<Arr p={[80, 422, 108, 422]} on={d} />
				<Arr p={[160, 422, 190, 422]} c="orange" on={d} flow={s === 4} />
				<G o={d} d={0.4}>
					<Num x={175} y={384} n="1" c="orange" hot={s === 4} />
					<Cells x={196} y={410} rows={1} cols={3} cw={42} ch={24} c="orange" t={(_, j) => ['q_T', 'k_T', 'v_T'][j]} />
					<T x={258} y={452} c="muted" size={13} math>
						{'(1 × d)(d × d_k)'}
					</T>
				</G>
				<G o={d ? 1 : 0.25}>
					<T x={418} y={344} b>
						KV cache
					</T>
					{[0, 1].map((i) => (
						<Cells key={i} x={376 + i * 44} y={356} rows={6} cols={1} cw={38} ch={22} c="blue" />
					))}
				</G>
				<Arr p={[324, 424, 372, 498]} c="orange" on={s >= 5} flow={s === 5} />
				<G o={s >= 5} d={0.5}>
					<Num x={352} y={424} n="2" c="orange" hot={s === 5} />
					{[0, 1].map((i) => (
						<Cells key={i} x={376 + i * 44} y={488} rows={1} cols={1} cw={38} ch={22} c="orange" />
					))}
					<T x={418} y={522} c="muted" size={12}>
						blue: stored, read again; orange: appended now
					</T>
				</G>
				<Arr p={[464, 422, 508, 422]} c="violet" on={s >= 6} flow={s === 6} />
				<G o={s >= 6} d={0.3}>
					<Num x={486} y={384} n="3" c="violet" hot={s === 6} />
					<T x={600} y={390} b>
						scores
					</T>
					<Cells x={516} y={410} rows={1} cols={7} cw={24} c="violet" d={(_, j) => j * 0.1} />
					<T x={600} y={454} c="muted" size={13} math>
						{'q_TK_{cache}^⊤/√d_k\n1 × T'}
					</T>
				</G>
				<Arr p={[688, 422, 716, 422]} c="green" on={s >= 7} flow={s === 7} />
				<G o={s >= 7} d={0.3}>
					<Num x={702} y={384} n="4" c="green" hot={s === 7} />
					<Cells x={720} y={410} rows={1} cols={1} cw={40} ch={24} c="green" t={() => 'o_T'} />
				</G>
				<Arr p={[764, 422, 796, 422]} c="green" on={s >= 7} d={0.6} />
				<G o={s >= 7} d={0.9}>
					<T x={802} y={428} a="start" c="green" size={14}>
						{'next token x_{T+1}:\nthe input of\nthe next step'}
					</T>
				</G>
			</>
		);
	},
};

/* 5 ── where decode time goes ────────────────────────────────────────────── */
const lg = (v: number) => ((Math.log10(v) - Math.log10(0.005)) / (Math.log10(100) - Math.log10(0.005))) * 270;
const memoryBound: Scene = {
	w: 960,
	h: 380,
	dur: 3.8,
	caps: [
		'H100 SXM: it can do ~295 operations in the time it loads 1 byte',
		'Every decode step: all weights + whole cache cross the 3.35 TB/s link',
		'**Prefill, 1000-token prompt:** 4.8 ms of memory time, 16.8 ms of compute → compute-bound',
		'**Decode, 1 token, 8K cache:** 5.1 ms of memory time, 0.021 ms of compute → memory-bound',
	],
	draw: (s) => {
		const groups = [
			{ y: 90, t: 'prefill,\n1000-token prompt\n→ compute-bound', mem: 4.8, cmp: 16.8, at: 2 },
			{ y: 220, t: 'decode, 1 token,\n8K cache\n→ memory-bound', mem: 5.1, cmp: 0.021, at: 3 },
		];
		return (
			<>
				<Panel x={8} y={20} w={176} h={300} />
				<T x={96} y={42} b>
					GPU memory (HBM)
				</T>
				<T x={96} y={64} c="muted" size={12}>
					80 GB, large but slow to reach
				</T>
				<Box x={96} y={142} w={144} h={120} size={15} hot={s === 1}>
					{'weights\n16.1 GB'}
				</Box>
				<Box x={96} y={260} w={144} h={80} c="blue" size={14} hot={s === 1}>
					{'KV cache\n1.07 GB at 8K tokens'}
				</Box>
				<Arr p={[188, 170, 290, 170]} w={5} flow={s === 1 || s === 3} />
				<T x={238} y={146} b>
					3.35 TB/s
				</T>
				<T x={238} y={214} c="muted" size={12.5}>
					{'every decode step:\nall weights +\nwhole cache'}
				</T>
				<Panel x={296} y={76} w={170} h={190} c="orange" />
				<T x={381} y={98} b>
					compute units
				</T>
				<T x={381} y={124} size={14}>
					989 TFLOPS (BF16)
				</T>
				<Box x={381} y={204} w={148} h={90} c="orange" dash size={12.5} fill="var(--fn-surface)">
					{'small on-chip memory:\nholds only the numbers\nbeing used right now'}
				</Box>
				<T x={238} y={350} c="muted" size={13}>
					H100 SXM: it can do ~295 operations in the time it loads 1 byte
				</T>
				<G o={s >= 2 ? 1 : 0.15}>
					<T x={740} y={16} size={14}>
						Llama-3-8B on one H100: ideal times at peak speed
					</T>
					<rect x={560} y={34} width={14} height={11} fill={hue('orange')} />
					<T x={580} y={40} a="start" size={12.5}>
						compute time
					</T>
					<rect x={690} y={34} width={14} height={11} fill={hue('blue')} />
					<T x={710} y={40} a="start" size={12.5}>
						memory time (load weights + cache)
					</T>
					<line x1={620} y1={66} x2={620} y2={320} stroke="var(--fn-muted)" />
					<line x1={620} y1={320} x2={900} y2={320} stroke="var(--fn-muted)" />
					{[0.01, 0.1, 1, 10, 100].map((v) => (
						<g key={v}>
							<line x1={620 + lg(v)} y1={320} x2={620 + lg(v)} y2={325} stroke="var(--fn-muted)" />
							<T x={620 + lg(v)} y={336} size={12} c="muted">
								{String(v)}
							</T>
						</g>
					))}
					<T x={755} y={358} c="muted" size={13}>
						time per forward pass (ms, log scale)
					</T>
				</G>
				{groups.map((g) => (
					<g key={g.y}>
						<G o={s >= g.at}>
							<T x={612} y={g.y + 40} a="end" size={12.5}>
								{g.t}
							</T>
						</G>
						<Bar x={620} y={g.y} w={lg(g.mem)} h={38} c="blue" on={s >= g.at} />
						<Bar x={620} y={g.y + 41} w={lg(g.cmp)} h={38} c="orange" on={s >= g.at} d={0.4} />
						<G o={s >= g.at} d={0.8}>
							<T x={628 + lg(g.mem)} y={g.y + 19} a="start" size={14}>{`${g.mem} ms`}</T>
							<T x={628 + lg(g.cmp)} y={g.y + 60} a="start" size={14}>{`${g.cmp} ms`}</T>
						</G>
					</g>
				))}
			</>
		);
	},
};

/* 6, 8 ── query heads and the KV heads they read ─────────────────────────── */
const QC: Hue[] = ['blue', 'orange', 'green', 'violet'];
function HeadsPanel({ x, w, groups, on, colors, flow, names }: { x: number; w: number; groups: number[]; on: boolean; colors: Hue[]; flow: boolean; names?: boolean }) {
	const G0 = Math.max(...groups) + 1;
	const qx = (i: number) => x + (w * (i + 0.5)) / 4;
	const kx = (g: number) => {
		const m = groups.map((v, i) => (v === g ? qx(i) : 0)).filter(Boolean);
		return m.reduce((a, b) => a + b, 0) / m.length;
	};
	return (
		<G o={on ? 1 : 0.12}>
			<Panel x={x} y={190} w={w} h={164} dash />
			{groups.map((g, i) => {
				const c = colors[i];
				const off = qx(i) - kx(g);
				return (
					<g key={i}>
						<Box x={qx(i)} y={102} w={42} h={36} c={c} math>
							{`q_${i + 1}`}
						</Box>
						<Arr p={[qx(i), 124, kx(g) + Math.sign(off) * (Math.abs(off) > w / 4 ? 20 : off ? 7 : 0), 220]} c={c} on={on} flow={flow} d={i * 0.1} />
					</g>
				);
			})}
			{[...Array(G0).keys()].map((g) => {
				const c = G0 === 1 ? 'grey' : colors[groups.indexOf(g)];
				return (
					<g key={g}>
						{[-1, 1].map((k) => (
							<g key={k}>
								<Cells x={kx(g) + (k < 0 ? -26 : 2)} y={226} rows={5} cols={1} cw={24} ch={20} c={c} />
								<T x={kx(g) + k * 14} y={338} math size={14}>
									{`${k < 0 ? 'K' : 'V'}${G0 > 1 ? `_${g + 1}` : ''}`}
								</T>
							</g>
						))}
					</g>
				);
			})}
			{names &&
				[0, 1].map((g) => (
					<g key={g}>
						<Panel x={qx(g * 2) - 28} y={76} w={qx(1) - qx(0) + 56} h={52} c={colors[g * 2]} dash fill="none" />
						<T x={(qx(g * 2) + qx(g * 2 + 1)) / 2} y={66} c={colors[g * 2]} size={13}>
							{`group ${g + 1}`}
						</T>
					</g>
				))}
		</G>
	);
}
const mhaVsMqa: Scene = {
	w: 900,
	h: 400,
	dur: 3.8,
	caps: [
		'**Multi-head attention (MHA):** 4 query heads, each with its own key and value head',
		'MHA stores $2 \\cdot h \\cdot d_k$ numbers per token ($h = 4$: 8 vectors)',
		'**Multi-query attention (MQA):** 4 query heads share 1 key head and 1 value head',
		'MQA stores $2 \\cdot d_k$ numbers per token ($h\\times$ smaller: 2 vectors)',
		'Each cached key is read once and used by all $h$ queries',
	],
	draw: (s) => (
		<>
			<T x={225} y={18} b size={17}>
				Multi-head attention (MHA)
			</T>
			<T x={225} y={44} c="muted" size={13}>
				4 query heads, each with its own key and value head
			</T>
			<T x={14} y={102} rot={-90} c="muted" size={13}>
				queries
			</T>
			<T x={18} y={272} rot={-90} c="muted" size={12.5}>
				{'KV cache, one layer\n(rows = tokens)'}
			</T>
			<HeadsPanel x={44} w={370} groups={[0, 1, 2, 3]} colors={QC} on flow={s === 0} />
			<G o={s >= 1}>
				<T x={229} y={378}>
					{'stores 2·h·d_k numbers per token (h = 4: 8 vectors)'}
				</T>
			</G>
			<G o={s >= 2 ? 1 : 0.12}>
				<T x={680} y={18} b size={17}>
					Multi-query attention (MQA)
				</T>
				<T x={680} y={44} c="muted" size={13}>
					4 query heads share 1 key head and 1 value head
				</T>
			</G>
			<HeadsPanel x={496} w={370} groups={[0, 0, 0, 0]} colors={QC} on={s >= 2} flow={s === 2 || s === 4} />
			<G o={s >= 3}>
				<T x={681} y={378}>
					{'stores 2·d_k numbers per token (h× smaller: 2 vectors)'}
				</T>
			</G>
			<G o={s >= 4}>
				<T x={788} y={280} c="muted" size={13}>
					{'each cached key\nis read once and\nused by all h queries'}
				</T>
			</G>
		</>
	),
};
const gqaLayout: Scene = {
	w: 940,
	h: 400,
	dur: 4,
	caps: [
		'**MHA:** 4 KV heads, one per query head. Stores $2 \\cdot 4 \\cdot d_k$ numbers per token',
		'**GQA ($G = 2$):** 2 KV heads, one per group of 2. Stores $2 \\cdot 2 \\cdot d_k$ numbers per token',
		'**MQA:** 1 KV head shared by all. Stores $2 \\cdot 1 \\cdot d_k$ numbers per token',
	],
	draw: (s) => (
		<>
			<T x={18} y={272} rot={-90} c="muted" size={12.5}>
				{'KV cache, one layer\n(rows = tokens)'}
			</T>
			{[
				{ n: 'MHA', t: '4 KV heads: one per query head', g: [0, 1, 2, 3], c: QC, k: 4 },
				{ n: 'GQA (G = 2)', t: '2 KV heads: one per group of 2', g: [0, 0, 1, 1], c: ['blue', 'blue', 'green', 'green'] as Hue[], k: 2 },
				{ n: 'MQA', t: '1 KV head shared by all', g: [0, 0, 0, 0], c: ['grey', 'grey', 'grey', 'grey'] as Hue[], k: 1 },
			].map((p, i) => {
				const x = 44 + i * 302;
				return (
					<g key={p.n}>
						<G o={s >= i ? 1 : 0.12}>
							<T x={x + 140} y={16} b size={17}>
								{p.n}
							</T>
							<T x={x + 140} y={42} c="muted" size={13}>
								{p.t}
							</T>
							<T x={x + 140} y={378}>
								{`stores 2·${p.k}·d_k numbers per token`}
							</T>
						</G>
						<HeadsPanel x={x} w={280} groups={p.g} colors={p.c} on={s >= i} flow={s === i} names={i === 1} />
					</g>
				);
			})}
		</>
	),
};

/* 7 ── four features squeezed into a two-number key ──────────────────────── */
const FEAT: { n: string; t: string; c: Hue; v: [number, number]; lx: number; ly: number }[] = [
	{ n: 'A', t: 'A: noun', c: 'blue', v: [1, 0], lx: 0, ly: 18 },
	{ n: 'B', t: 'B: subject', c: 'orange', v: [0.71, 0.71], lx: 14, ly: -14 },
	{ n: 'C', t: 'C: previous token', c: 'green', v: [0, 1], lx: 0, ly: -16 },
	{ n: 'D', t: 'D: plural', c: 'violet', v: [-0.71, 0.71], lx: -14, ly: -14 },
];
const TOK: { n: string; f: number[]; v: [number, number]; c: Hue; at: number; lx: number; ly: number }[] = [
	{ n: 't1 (A, D)', f: [0, 3], v: [0.29, 0.71], c: 'blue', at: 1, lx: -4, ly: -15 },
	{ n: 't2 (B)', f: [1], v: [0.71, 0.71], c: 'red', at: 2, lx: 26, ly: -13 },
	{ n: 't3 (A)', f: [0], v: [1, 0], c: 'blue', at: 2, lx: 6, ly: 17 },
	{ n: 't4 (C, D)', f: [2, 3], v: [-0.71, 1.71], c: 'red', at: 3, lx: 0, ly: -15 },
];
const crosstalk: Scene = {
	w: 960,
	h: 380,
	dur: 3.6,
	caps: [
		'MQA: 4 features must share a 2-number key ($d_k = 2$)',
		'Each key = sum of its features: t1 has A and D, so its key is $(1, 0) + (-0.71, 0.71) = (0.29, 0.71)$',
		't2 has only B: $(0.71, 0.71)$. t3 has only A: $(1, 0)$',
		't4 has C and D: $(0, 1) + (-0.71, 0.71) = (-0.71, 1.71)$',
		"Head A reads only the horizontal part: head A's score = first number (projection onto A's direction)",
		'MHA (own key, $d_k = 1$): head A scores 1, 0, 1, 0',
		'MQA (shared key): head A scores 0.29, 0.71, 1.00, −0.71',
		't2 has no A, but beats t1',
	],
	draw: (s) => {
		const L = { x: 150, y: 250, k: 96 };
		const M = { x: 452, y: 290, k: 112 };
		const act = TOK.filter((t) => t.at === s && s < 4).flatMap((t) => t.f);
		const by = 230;
		return (
			<>
				<T x={150} y={30} size={14}>
					{'MQA: 4 features must share\na 2-number key (d_k = 2)'}
				</T>
				<line x1={20} y1={L.y} x2={284} y2={L.y} stroke="var(--fn-border-strong)" />
				<line x1={L.x} y1={110} x2={L.x} y2={290} stroke="var(--fn-border-strong)" />
				{FEAT.map((f, i) => (
					<G key={f.n} o={s >= 1 && s <= 3 && !act.includes(i) ? 0.25 : 1}>
						<Arr p={[L.x, L.y, L.x + f.v[0] * L.k, L.y - f.v[1] * L.k]} c={f.c} w={3} />
						<T x={L.x + f.v[0] * L.k + f.lx} y={L.y - f.v[1] * L.k + f.ly} c={f.c} b size={14}>
							{f.t}
						</T>
					</G>
				))}
				<G o={s >= 1 ? 1 : 0.15}>
					<T x={460} y={30} size={14}>
						{'each key = sum of its features;\nhead A reads only the horizontal part'}
					</T>
					<line x1={330} y1={M.y} x2={600} y2={M.y} stroke="var(--fn-border-strong)" />
					<line x1={M.x} y1={80} x2={M.x} y2={320} stroke="var(--fn-border-strong)" />
				</G>
				{TOK.map((t) => {
					const ex = M.x + t.v[0] * M.k;
					const ey = M.y - t.v[1] * M.k;
					let cx = 0;
					let cy = 0;
					return (
						<g key={t.n}>
							{t.f.length > 1 &&
								t.f.map((f) => {
									const a: [number, number, number, number] = [M.x + cx * M.k, M.y - cy * M.k, M.x + (cx + FEAT[f].v[0]) * M.k, M.y - (cy + FEAT[f].v[1]) * M.k];
									cx += FEAT[f].v[0];
									cy += FEAT[f].v[1];
									return <Arr key={f} p={a} c={FEAT[f].c} w={1.6} dash on={s === t.at} />;
								})}
							<Arr p={[M.x, M.y, ex, ey]} c={t.c} w={3} on={s >= t.at} d={t.f.length > 1 ? 0.7 : 0.2} />
							<G o={s >= t.at} d={0.8}>
								<T x={ex + t.lx} y={ey + t.ly} c={t.c} size={13}>
									{t.n}
								</T>
							</G>
							{t.v[1] > 0 && <Arr p={[ex, ey, ex, M.y]} w={1.3} dash head={false} on={s >= 4} />}
							<G o={s >= 4} d={0.3}>
								<circle cx={ex} cy={M.y} r={4.5} fill={hue(t.c)} />
							</G>
						</g>
					);
				})}
				<G o={s >= 4}>
					<T x={466} y={344} c="muted" size={12.5}>
						{"head A's score = first number\n(projection onto A's direction)"}
					</T>
				</G>
				<G o={s >= 5 ? 1 : 0.12}>
					<T x={800} y={20} size={14}>
						{"head A's scores (A = has A)"}
					</T>
					<line x1={660} y1={by} x2={945} y2={by} stroke="var(--fn-muted)" />
					<line x1={660} y1={90} x2={660} y2={325} stroke="var(--fn-muted)" />
					{[1, 0.5, 0, -0.5].map((v) => (
						<T key={v} x={653} y={by - v * 110} a="end" c="muted" size={12}>
							{v.toFixed(1).replace('-', '−')}
						</T>
					))}
					{TOK.map((t, i) => (
						<T key={t.n} x={702 + i * 68} y={344} size={12.5}>
							{t.n.replace(' ', '\n')}
						</T>
					))}
					<rect x={672} y={52} width={12} height={10} fill={hue('grey')} />
					<T x={690} y={57} a="start" size={12.5}>
						{'MHA (own key, d_k = 1)'}
					</T>
					<rect x={832} y={52} width={12} height={10} fill={hue('blue')} />
					<T x={850} y={57} a="start" size={12.5}>
						MQA (shared key)
					</T>
				</G>
				{TOK.map((t, i) => {
					const x = 702 + i * 68;
					const v = t.v[0];
					const own = t.f.includes(0) ? 110 : 0;
					return (
						<g key={t.n}>
							<Bar x={x - 25} y={by} w={24} h={own} up c="grey" on={s >= 5} />
							<g transform={v < 0 ? `rotate(180 ${x + 13} ${by})` : undefined}>
								<Bar x={x + 1} y={by} w={24} h={Math.abs(v) * 110} up c={t.c} on={s >= 6} />
							</g>
							<G o={s >= 6} d={0.5}>
								<T x={x + 13} y={by - v * 110 + (v < 0 ? 11 : -11)} size={13}>
									{v.toFixed(2).replace('-', '−')}
								</T>
							</G>
						</g>
					);
				})}
				<G o={s >= 7}>
					<T x={778} y={92} c="red" size={13} b>
						{'t2 has no A,\nbut beats t1'}
					</T>
				</G>
				<Arr p={[781, 112, 783, 134]} c="red" w={1.6} on={s >= 7} />
			</>
		);
	},
};

/* 9 ── decode-step time against G ────────────────────────────────────────── */
const DIAL: [string, string, number, number][] = [
	['G = 1', '128 key slots\n(MQA)', 4.8, 6.1],
	['G = 2', '256 key slots', 4.9, 7.4],
	['G = 4', '512 key slots', 5.0, 9.9],
	['G = 8', '1024 key slots\n(Llama-3-8B)', 5.1, 15.1],
	['G = 16', '2048 key slots', 5.4, 25.3],
	['G = 32', '4096 key slots\n(MHA)', 6.1, 45.8],
];
const gqaDial: Scene = {
	w: 900,
	h: 440,
	dur: 3.8,
	caps: [
		'Reading the weights alone: 4.8 ms, whatever $G$ is',
		'Batch 1, 8K tokens each: between 4.8 and 6.1 ms',
		'Batch 32, 8K tokens each: from 6.1 ms at $G = 1$ to 45.8 ms at $G = 32$',
		'Batch 32 at $G = 16$ and $G = 32$: cache + weights exceed 80 GB, so these would not even fit',
	],
	draw: (s) => {
		const y0 = 360;
		const k = 6.6;
		return (
			<>
				<T x={470} y={14} size={15}>
					Llama-3-8B shape on one H100: more KV groups = more room, more bytes to read
				</T>
				<line x1={60} y1={40} x2={60} y2={y0} stroke="var(--fn-muted)" />
				<line x1={60} y1={y0} x2={892} y2={y0} stroke="var(--fn-muted)" />
				{[0, 10, 20, 30, 40].map((v) => (
					<T key={v} x={52} y={y0 - v * k} a="end" c="muted" size={13}>
						{String(v)}
					</T>
				))}
				<T x={16} y={200} rot={-90} c="muted" size={13}>
					ideal time per decode step (ms)
				</T>
				{DIAL.map(([g, t, a, b], i) => {
					const x = 128 + i * 138;
					const no = i > 3;
					return (
						<g key={g}>
							<Bar x={x - 50} y={y0} w={49} h={a * k} up c="green" on={s >= 1} d={i * 0.12} />
							<g className="fk-g" style={{ opacity: no && s >= 3 ? 0.45 : 1 }}>
								<Bar x={x + 1} y={y0} w={49} h={b * k} up c="violet" on={s >= 2} d={i * 0.18} />
							</g>
							<G o={s >= 1} d={0.7}>
								<T x={x - 26} y={y0 - a * k - 11} size={13}>
									{a.toFixed(1)}
								</T>
							</G>
							<G o={s >= 2} d={0.7}>
								<T x={x + 26} y={y0 - b * k - 11} size={13}>
									{b.toFixed(1)}
								</T>
							</G>
							{no && (
								<G o={s >= 3}>
									<T x={x + 26} y={y0 - 22} size={26} c="red" b>
										×
									</T>
								</G>
							)}
							<T x={x} y={y0 + 16} size={14} b>
								{g}
							</T>
							<T x={x} y={y0 + 34 + (t.includes('\n') ? 8 : 0)} c="muted" size={12.5}>
								{t}
							</T>
						</g>
					);
				})}
				<line x1={60} y1={y0 - 4.8 * k} x2={892} y2={y0 - 4.8 * k} stroke="var(--fn-text)" strokeDasharray="6 5" strokeWidth={1.4} />
				<line x1={84} y1={58} x2={112} y2={58} stroke="var(--fn-text)" strokeDasharray="6 5" strokeWidth={1.4} />
				<T x={122} y={58} a="start" size={14}>
					reading the weights alone: 4.8 ms
				</T>
				<rect x={84} y={76} width={28} height={12} fill={hue('green')} />
				<T x={122} y={82} a="start" size={14}>
					batch 1, 8K tokens each
				</T>
				<rect x={84} y={100} width={28} height={12} fill={hue('violet')} />
				<T x={122} y={106} a="start" size={14}>
					batch 32, 8K tokens each
				</T>
				<G o={s >= 3}>
					<T x={84} y={156} a="start" c="red" size={14}>
						{'batch 32 at G = 16 and G = 32: cache + weights\nexceed 80 GB, so these would not even fit'}
					</T>
				</G>
			</>
		);
	},
};

const scenes = { noCache, decodeStep, layers, prefillDecode, memoryBound, mhaVsMqa, crosstalk, gqaLayout, gqaDial, ...mlaScenes };

export default function Lesson3({ scene, ...rest }: FigureProps & { scene: keyof typeof scenes }) {
	return <FigurePlayer scene={scenes[scene]} {...rest} />;
}
