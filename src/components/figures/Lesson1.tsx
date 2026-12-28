/** Animations for "Scaled Dot-Product Attention". Labels and numbers come from the note's own figures. */
import FigurePlayer, { type FigureProps } from './FigurePlayer';
import { Arr, Box, Cells, G, Num, T, hue, soft, type Hue, type Scene } from './kit';

/* 1 ── "it" looks back at trophy and suitcase, and ahead to big ─────────── */
const WORDS = ['The', 'trophy', "didn't", 'fit', 'into', 'the', 'brown', 'suitcase', 'because', 'it', 'was', 'too', 'big', '.'];
const wordW = WORDS.map((w) => w.length * 8.1 + 16);
const wordX = wordW.map((w, i) => 22 + wordW.slice(0, i).reduce((a, b) => a + b + 9, 0) + w / 2);
const trophy: Scene = {
	w: 860,
	h: 300,
	caps: [
		'query from "it": which words tell me what I refer to?',
		'**trophy**: 8 tokens back',
		'**suitcase**: 2 back',
		'**big**: 3 ahead',
		'Illustrative weights (arrow thickness), not measured from a trained model',
	],
	draw: (s) => {
		const links: { to: number; c: Hue; w: number; bend: number; label: string; at: number }[] = [
			{ to: 1, c: 'blue', w: 6, bend: -62, label: '8 tokens back', at: 1 },
			{ to: 7, c: 'orange', w: 2.2, bend: -26, label: '2 back', at: 2 },
			{ to: 12, c: 'green', w: 4.5, bend: 40, label: '3 ahead', at: 3 },
		];
		return (
			<>
				{WORDS.map((w, i) => {
					const l = links.find((k) => k.to === i);
					const lit = i === 9 ? true : l ? s >= l.at : false;
					const c: Hue = i === 9 ? 'blue' : l ? l.c : 'grey';
					return (
						<g key={i}>
							<rect className="fk-box" x={wordX[i] - wordW[i] / 2} y={182} width={wordW[i]} height={34} rx={6} fill={lit ? soft(c, 20) : 'var(--fn-surface)'} stroke={lit ? hue(c) : 'var(--fn-border-strong)'} strokeWidth={lit ? 2 : 1} />
							<T x={wordX[i]} y={199} c={lit ? c : 'text'} b={lit}>
								{w}
							</T>
						</g>
					);
				})}
				{links.map((l) => (
					<g key={l.to}>
						<Arr p={[wordX[9] + (l.to > 9 ? 6 : -4), 176, wordX[l.to], 176]} bend={l.bend} c={l.c} w={l.w} on={s >= l.at} flow={s === l.at || s === 4 ? 'back' : false} />
						<G o={s >= l.at} d={0.3}>
							<T x={wordX[l.to]} y={238} c={l.c} size={14}>
								{l.label}
							</T>
						</G>
					</g>
				))}
				<T x={wordX[9]} y={272} c="muted" size={14}>
					{'query from "it":\nwhich words tell me what I refer to?'}
				</T>
			</>
		);
	},
};

/* 2 ── RNN hops vs one attention step ────────────────────────────────────── */
const paths: Scene = {
	w: 880,
	h: 290,
	dur: [2.4, 1.6, 1.6, 1.6, 1.6, 2, 4],
	caps: [
		'RNN: token 1 reaches token 6 through 5 hidden-state updates. Self-attention: every token reaches every other in 1 step',
		'Self-attention: every token reaches every other in 1 step',
		'RNN: fixed-size state h carries everything; steps run one after another',
		'RNN: fixed-size state h carries everything; steps run one after another',
		'RNN: fixed-size state h carries everything; steps run one after another',
		'RNN: token 1 reaches token 6 through 5 hidden-state updates',
		'Self-attention: path length O(1); all pairs computed in parallel (cost: N² pairs)',
	],
	draw: (s) => {
		const lx = (i: number) => 40 + i * 70;
		const rx = (i: number) => 490 + i * 70;
		const pairs = [0, 1, 2, 3, 4, 5].flatMap((i) => [0, 1, 2, 3, 4, 5].filter((j) => j > i).map((j) => [i, j]));
		return (
			<>
				<T x={215} y={20} b>
					RNN
				</T>
				<T x={665} y={20} b>
					Self-attention
				</T>
				<line x1={440} y1={10} x2={440} y2={280} stroke="var(--fn-border)" />
				{pairs.map(([i, j]) => {
					const main = i === 0 && j === 5;
					return <Arr key={`${i}${j}`} p={[rx(i), 186, rx(j), 186]} bend={(j - i) * 14} c="blue" w={main ? 4.5 : 1.6} o={main ? 1 : 0.45} on={s >= 1} head={false} flow={main && s === 1} />;
				})}
				{[0, 1, 2, 3, 4, 5].map((i) => {
					const reached = i <= Math.min(s, 5);
					const rr = i === 0 || s >= 1;
					return (
						<g key={i}>
							{i < 5 && <Arr p={[lx(i) + 23, 210, lx(i + 1) - 23, 210]} c="orange" w={3.4} on={s >= i + 1} flow={s === i + 1} />}
							{i < 5 && (
								<G o={s >= i + 1}>
									<T x={lx(i) + 35} y={180} c="orange" b size={14}>
										{String(i + 1)}
									</T>
								</G>
							)}
							<circle className="fk-box" cx={lx(i)} cy={210} r={21} fill={reached ? soft('orange', 24) : 'var(--fn-surface)'} stroke={reached ? hue('orange') : hue('grey')} strokeWidth={2} />
							<T x={lx(i)} y={210}>{`x${i + 1}`}</T>
							<circle className="fk-box" cx={rx(i)} cy={210} r={21} fill={rr ? soft('blue', 24) : 'var(--fn-surface)'} stroke={rr ? hue('blue') : hue('grey')} strokeWidth={2} />
							<T x={rx(i)} y={210}>{`x${i + 1}`}</T>
						</g>
					);
				})}
				<T x={215} y={262} c="muted" size={13}>
					{'fixed-size state h carries everything;\nsteps run one after another'}
				</T>
				<T x={665} y={262} c="muted" size={13}>
					{'path length O(1); all pairs computed\nin parallel (cost: N² pairs)'}
				</T>
			</>
		);
	},
};

/* 3 ── From one fixed vector c to a new c_i per output word ──────────────── */
const history: Scene = {
	w: 880,
	h: 400,
	dur: 4,
	caps: [
		'① $h_j = f(x_j,\\ h_{j-1})$ encoder RNN: one state per source word',
		'② $c = h_T$ the ONLY thing the decoder gets from the source',
		'③ $s_i = f(s_{i-1},\\ y_{i-1},\\ c)$ decoder state: same $c$ for every $i$. ④ $p(y_i \\mid y_{<i},\\ x) = g(y_{i-1},\\ s_i,\\ c)$ next-word distribution',
		'⑤ long sentence ⇒ $c$ is too small: the bottleneck that attention removes',
		'① $h_j = [\\overrightarrow{h_j};\\ \\overleftarrow{h_j}]$ bidirectional encoder: each $h_j$ sees the whole sentence',
		'② $e_{ij} = v_a^\\top \\tanh(W_a s_{i-1} + U_a h_j)$ additive score: query = PREVIOUS decoder state $s_{i-1}$',
		'③ $\\alpha_{ij} = \\exp(e_{ij}) / \\sum_k \\exp(e_{ik})$ softmax over source positions $j$: weights sum to 1',
		'④ $c_i = \\sum_j \\alpha_{ij} h_j$ a new context vector for EVERY output word',
		'⑤ $s_i = f(s_{i-1},\\ y_{i-1},\\ c_i)$ decoder state now reads $c_i$, not one fixed $c$. ⑥ $p(y_i \\mid y_{<i},\\ x) = g(y_{i-1},\\ s_i,\\ c_i)$ next-word distribution',
		'Transformer view of (b): query $= s_{i-1}$, keys = values $= h_j$. Score: additive (2014) → dot product $h_t^\\top \\bar h_s$ (Luong 2015) → scaled dot product $q \\cdot k/\\sqrt{d_k}$, no RNN (Vaswani 2017)',
	],
	draw: (s) => {
		const a = s < 4;
		const hx = (i: number) => 80 + i * 100;
		return (
			<>
				<G o={a}>
					<T x={20} y={20} a="start" b size={17}>
						(a) Encoder-decoder without attention
					</T>
					<T x={230} y={95} c="blue" size={14}>
						encoder (reads the source)
					</T>
					<T x={730} y={65} c="orange" size={14}>
						decoder (writes the output)
					</T>
					{[0, 1, 2, 3].map((i) => (
						<g key={i}>
							<Arr p={[hx(i), 272, hx(i), 225]} on={a} d={i * 0.25} />
							<T x={hx(i)} y={288} math c="muted">{`x_${i + 1}`}</T>
							<Box x={hx(i)} y={200} w={62} h={42} c="blue" math hot={s === 0}>{`h_${i + 1}`}</Box>
							{i < 3 && <Arr p={[hx(i) + 32, 200, hx(i + 1) - 33, 200]} c="blue" on={a} d={0.3 + i * 0.4} flow={s === 0} />}
						</g>
					))}
					<Num x={32} y={165} n="1" c="blue" />
					<G o={s >= 1}>
						<Arr p={[412, 200, 466, 200]} c="red" w={4} on={s >= 1} flow={s === 1} />
						<rect className={`fk-box${s === 3 ? ' is-hot' : ''}`} x={468} y={174} width={60} height={52} rx={6} fill={soft('red', s === 3 ? 45 : 18)} stroke={hue('red')} strokeWidth={s === 3 ? 4 : 2} />
						<T x={498} y={200} math size={22}>
							c
						</T>
						<Num x={498} y={150} n={s === 3 ? '5' : '2'} c="red" />
					</G>
					{[0, 1, 2].map((i) => {
						const x = 620 + i * 100;
						return (
							<G key={i} o={s >= 2 ? 1 : 0} d={i * 0.4}>
								<Arr p={[505, 228, x, 224]} bend={-22 - i * 22} c="red" dash on={s >= 2} d={i * 0.4} flow={s === 2 || s === 3} />
								<Box x={x} y={200} w={62} h={42} c="orange" math>{`s_${i + 1}`}</Box>
								{i < 2 && <Arr p={[x + 32, 200, x + 67, 200]} c="orange" on={s >= 2} d={0.3 + i * 0.4} />}
								<Arr p={[x, 177, x, 134]} c="orange" on={s >= 2} d={0.5 + i * 0.4} />
								<T x={x} y={118} math c="muted">{`y_${i + 1}`}</T>
							</G>
						);
					})}
					<G o={s >= 2}>
						<Num x={575} y={165} n="3" c="orange" />
						<Num x={620} y={92} n="4" c="orange" />
						<T x={650} y={345} c="red" size={14}>
							dashed: the same c is read at every output step
						</T>
					</G>
				</G>

				<G o={!a}>
					<T x={20} y={20} a="start" b size={17}>
						(b) Attention: Bahdanau, Cho & Bengio 2014
					</T>
					{[0, 1, 2, 3].map((i) => (
						<g key={i}>
							<Arr p={[hx(i), 372, hx(i), 337]} on={!a} />
							<T x={hx(i)} y={387} math c="muted">{`x_${i + 1}`}</T>
							{i < 3 && <Arr p={[hx(i) + 32, 306, hx(i + 1) - 33, 306]} c="blue" on={!a} d={i * 0.2} flow={s === 4} />}
							{i < 3 && <Arr p={[hx(i + 1) - 32, 322, hx(i) + 33, 322]} c="blue" on={!a} d={(2 - i) * 0.2} flow={s === 4} />}
							<Arr p={[hx(i) + 6, 291, 268 + i * 14, 195]} c="blue" w={1.6} on={s >= 5} d={i * 0.15} flow={s === 5} />
							<Arr p={[hx(i) + 16, 291, 574, 92 + i * 5]} bend={24} c="violet" w={1.3} dash on={s >= 7} d={i * 0.15} flow={s === 7} />
							<Box x={hx(i)} y={314} w={62} h={42} c="blue" math hot={s === 4}>{`h_${i + 1}`}</Box>
						</g>
					))}
					<Num x={32} y={280} n="1" c="blue" />
					<Box x={660} y={314} w={72} h={42} c="orange" math hot={s === 5}>
						{'s_{i−1}'}
					</Box>
					<G o={s >= 5}>
						<Arr p={[640, 292, 332, 170]} bend={36} c="orange" w={2.8} on={s >= 5} flow={s === 5} />
						<Box x={290} y={172} w={76} h={42} c="orange" math hot={s === 5}>
							{'e_{ij}'}
						</Box>
						<Num x={236} y={158} n="2" c="orange" />
						<T x={262} y={136} c="muted" size={13}>
							score every hⱼ
						</T>
					</G>
					<G o={s >= 6}>
						<Arr p={[326, 156, 404, 108]} c="green" w={2.8} on={s >= 6} flow={s === 6} />
						<Box x={444} y={90} w={76} h={42} c="green" math hot={s === 6}>
							{'α_{ij}'}
						</Box>
						<Num x={390} y={74} n="3" c="green" />
						<T x={444} y={54} c="muted" size={13}>
							softmax
						</T>
					</G>
					<G o={s >= 7}>
						<Arr p={[484, 86, 574, 86]} c="violet" w={2.8} on={s >= 7} />
						<Box x={610} y={90} w={68} h={42} c="violet" math hot={s === 7}>
							c_i
						</Box>
						<Num x={660} y={74} n="4" c="violet" />
						<T x={612} y={54} c="muted" size={13}>
							weighted sum of hⱼ
						</T>
					</G>
					<G o={s >= 8}>
						<Arr p={[630, 113, 780, 291]} c="violet" w={3} on={s >= 8} flow={s === 8} />
						<Arr p={[697, 314, 762, 314]} c="orange" on={s >= 8} />
						<Arr p={[690, 380, 770, 338]} on={s >= 8} />
						<T x={666} y={386} math c="muted">
							{'y_{i−1}'}
						</T>
						<Box x={796} y={314} w={66} h={42} c="orange" math hot={s === 8}>
							s_i
						</Box>
						<Num x={848} y={290} n="5" c="orange" />
						<Arr p={[800, 291, 800, 246]} c="orange" on={s >= 8} d={0.5} />
						<T x={800} y={230} math c="muted">
							y_i
						</T>
						<Num x={834} y={230} n="6" c="orange" />
					</G>
					<G o={s >= 9}>
						<T x={660} y={347} c="orange" b size={14}>
							query
						</T>
						<T x={230} y={354} c="blue" b size={14}>
							keys = values
						</T>
					</G>
				</G>
			</>
		);
	},
};

/* 4 ── Hard dict lookup vs soft lookup ───────────────────────────────────── */
const KEYS = ['[1, 0]', '[0, 1]', '[1, 1]', '[−1, 0]'];
const SC = ['+0.71', '+0.35', '+1.06', '−0.71'];
const WT = [0.3, 0.21, 0.42, 0.07];
const VALS = ['[1, 0]', '[0, 1]', '[1, 1]', '[0, 0]'];
const AV = ['[0.30, 0.00]', '[0.00, 0.21]', '[0.42, 0.42]', '[0.00, 0.00]'];
const lookup: Scene = {
	w: 960,
	h: 370,
	caps: [
		'Hard lookup (Python dict): exact match → exactly one value',
		'weights are 0 or 1, not differentiable: no gradient tells it which key to prefer',
		'Soft lookup (attention): compare the query with every key → weights that sum to 1 → blend of all values',
		'score $q \\cdot k_j / \\sqrt{2}$',
		'weight $\\alpha_j$ (softmax), sum = 1.00',
		'value $v_j$, scaled by its weight: $\\alpha_j v_j$',
		'Every key gets some weight; the best match (key 3) gets the most. Smooth weights → gradients flow → $W_Q, W_K, W_V$ can be learned.',
	],
	dur: 3.4,
	draw: (s) => {
		const y = (i: number) => 118 + i * 58;
		const D = [
			['"dog"', '7'],
			['"cat"', '42'],
			['"car"', '3'],
			['"sun"', '9'],
		];
		const hot = s >= 1;
		return (
			<>
				<T x={12} y={18} a="start" b size={17}>
					Hard lookup (Python dict)
				</T>
				<T x={350} y={18} a="start" b size={17}>
					Soft lookup (attention)
				</T>
				<line x1={325} y1={8} x2={325} y2={360} stroke="var(--fn-border)" />
				<T x={42} y={170} c="muted" size={13}>
					query
				</T>
				<Box x={42} y={204} w={62} h={42} c="blue" b>
					"cat"
				</Box>
				<T x={146} y={80} c="muted" size={13}>
					key
				</T>
				<T x={222} y={80} c="muted" size={13}>
					value
				</T>
				{D.map(([k, v], i) => {
					const m = hot && i === 1;
					return (
						<G key={k} o={hot && !m ? 0.4 : 1}>
							<Box x={146} y={y(i)} w={62} h={38} c={m ? 'green' : 'grey'}>
								{k}
							</Box>
							<T x={187} y={y(i)} c="muted">
								→
							</T>
							<Box x={222} y={y(i)} w={44} h={38} c={m ? 'orange' : 'grey'}>
								{v}
							</Box>
						</G>
					);
				})}
				<Arr p={[74, 196, 112, 180]} c="green" w={3} on={hot} flow={s === 1} />
				<Arr p={[246, 176, 268, 176]} c="orange" w={3} on={hot} d={0.7} />
				<G o={hot} d={1}>
					<Box x={292} y={176} w={44} h={42} c="orange" b>
						42
					</Box>
				</G>

				<G o={s >= 2 ? 1 : 0.15}>
					<T x={380} y={158} c="muted" size={13}>
						query
					</T>
					<Box x={380} y={205} w={74} h={62} c="blue" b size={15}>
						{'q\n[1, 0.5]'}
					</Box>
					<T x={492} y={80} c="muted" size={13}>
						key kⱼ
					</T>
				</G>
				{KEYS.map((k, i) => (
					<g key={i}>
						<G o={s >= 2 ? 1 : 0.15}>
							<Box x={492} y={y(i)} w={70} h={38} c="green" size={15}>
								{k}
							</Box>
						</G>
						<Arr p={[419, 205 + (i - 1.5) * 8, 455, y(i)]} c="blue" w={1.2 + WT[i] * 8} on={s >= 2} d={i * 0.12} flow={s === 2 || s === 3} />
						<G o={s >= 3} d={i * 0.15}>
							<T x={572} y={y(i)} size={15}>
								{SC[i]}
							</T>
						</G>
						<G o={s >= 4}>
							<rect x={618} y={y(i) - 14} width={104} height={28} fill="var(--fn-surface-2)" />
							<rect className="fk-bar" x={618} y={y(i) - 14} width={s >= 4 ? WT[i] * 170 : 0} height={28} fill={hue('blue')} />
							<T x={618 + WT[i] * 170 + 6} y={y(i)} a="start" size={14} b={i === 2}>
								{WT[i].toFixed(2)}
							</T>
						</G>
						<G o={s >= 5} d={i * 0.12}>
							<Box x={772} y={y(i)} w={58} h={38} c="orange" size={14}>
								{VALS[i]}
							</Box>
						</G>
						<G o={s >= 5 ? (i === 3 ? 0.55 : 1) : 0} d={0.4 + i * 0.12} x={s >= 5 ? 0 : -30}>
							<T x={848} y={y(i)} size={13.5}>
								{AV[i]}
							</T>
						</G>
					</g>
				))}
				<G o={s >= 3}>
					<T x={572} y={80} c="muted" size={13}>
						score
					</T>
				</G>
				<G o={s >= 4}>
					<T x={670} y={80} c="muted" size={13}>
						weight αⱼ (softmax)
					</T>
					<T x={670} y={330} c="muted" size={13}>
						sum = 1.00
					</T>
				</G>
				<G o={s >= 5}>
					<T x={772} y={80} c="muted" size={13}>
						value vⱼ
					</T>
					<T x={848} y={80} c="muted" size={13}>
						αⱼvⱼ
					</T>
				</G>
				<G o={s >= 6}>
					<line x1={808} y1={314} x2={888} y2={314} stroke={hue('grey')} strokeWidth={1.5} />
					<Arr p={[848, 317, 848, 330]} c="violet" on={s >= 6} />
					<rect x={776} y={332} width={144} height={34} rx={6} fill={soft('violet', 18)} stroke={hue('violet')} strokeWidth={2} />
					<T x={848} y={349} b size={14}>
						output [0.72, 0.63]
					</T>
				</G>
			</>
		);
	},
};

/* 5 ── Shapes: project, then score, scale, softmax, mix ───────────────────── */
const Smat = [
	['3.48', '2.32', '1.96', '6.04'],
	['−7.84', '6.03', '3.23', '1.86'],
	['3.46', '−3.19', '−1.51', '−2.34'],
	['−1.76', '.53', '−.06', '−1.16'],
];
const Amat = [
	['.21', '.14', '.12', '.52'],
	['.00', '.62', '.23', '.14'],
	['.72', '.07', '.12', '.09'],
	['.16', '.36', '.29', '.20'],
];
const shapes: Scene = {
	w: 900,
	h: 440,
	dur: [3, 3, 3, 3, 4.5, 4, 4],
	caps: [
		'Step 1 · Project: the same X is multiplied by three learned matrices. One row = one token',
		'$Q = X W_Q$: rows of W match the columns of X (d = 8), so the first dimension of every W is d',
		'$K = X W_K$: each token gets its own query, key and value row',
		'$V = X W_V$: each token gets its own query, key and value row',
		'Step 2 · Score, scale, softmax, mix. Keys become columns: $S[i, j] = q_i \\cdot k_j$',
		'÷ √8 ≈ 2.83, one number; softmax each row: each row sums to 1',
		'row i $= \\sum_j A[i, j] \\cdot v_j$. The shape stays (N, N) through scaling and softmax: d_k is summed away inside each dot product',
	],
	draw: (s) => {
		const one = s < 4;
		const mats: { n: string; W: string; c: Hue; at: number; y: number; dim: string }[] = [
			{ n: 'Q', W: 'W_Q', c: 'blue', at: 1, y: 82, dim: 'd_k' },
			{ n: 'K', W: 'W_K', c: 'green', at: 2, y: 227, dim: 'd_k' },
			{ n: 'V', W: 'W_V', c: 'orange', at: 3, y: 372, dim: 'd_v' },
		];
		return (
			<>
				<G o={one}>
					<T x={110} y={150} b c="muted" size={17}>
						X
					</T>
					<Cells x={38} y={166} rows={4} cols={8} cw={18} ch={26} c="grey" />
					<T x={110} y={296} c="muted" size={13}>
						{'(N, d) = (4, 8)\none row = one token'}
					</T>
					{mats.map((m) => (
						<g key={m.n}>
							<Arr p={[188, 218, 300, m.y]} c={m.c} w={2.6} on={s >= m.at && one} flow={s === m.at} />
							<G o={s >= m.at} d={0.4}>
								<T x={318} y={m.y} size={20}>
									·
								</T>
								<Cells x={334} y={m.y - 52} rows={8} cols={8} cw={18} ch={13} c={m.c} />
								<T x={406} y={m.y - 67} math c={m.c} size={16}>
									{m.W}
								</T>
								<T x={406} y={m.y + 61} c="muted" size={12.5}>{`(d, ${m.dim}) = (8, 8)`}</T>
							</G>
							<G o={s >= m.at} d={0.9}>
								<T x={502} y={m.y} size={20}>
									=
								</T>
								<Cells x={526} y={m.y - 36} rows={4} cols={8} cw={18} ch={18} c={m.c} d={(i) => (s === m.at ? 0.9 + i * 0.2 : 0)} o={() => (s >= m.at ? 1 : 0)} />
								<T x={598} y={m.y - 48} b c={m.c} size={17}>
									{m.n}
								</T>
								<T x={598} y={m.y + 49} c="muted" size={12.5}>{`(N, ${m.dim}) = (4, 8)`}</T>
							</G>
						</g>
					))}
					<G o={s >= 1}>
						<T x={690} y={82} a="start" c="muted" size={13}>
							{'rows of W match the columns\nof X (d = 8), so the first\ndimension of every W is d'}
						</T>
					</G>
					<G o={s >= 3} d={1}>
						<T x={690} y={220} a="start" c="muted" size={13}>
							{'each token gets its own\nquery, key and value row'}
						</T>
					</G>
				</G>

				<G o={!one}>
					{/* Q · Kᵀ = S */}
					<T x={66} y={122} b c="blue" size={17}>
						Q
					</T>
					<Cells x={10} y={140} rows={4} cols={8} cw={14} ch={26} c="blue" />
					<T x={66} y={258} c="muted" size={12.5}>
						(4, 8)
					</T>
					<T x={134} y={192} size={20}>
						·
					</T>
					<T x={188} y={100} math c="green" size={17}>
						K^⊤
					</T>
					<Cells x={148} y={120} rows={8} cols={4} cw={20} ch={18} c="green" />
					<T x={188} y={282} c="muted" size={12.5}>
						{'(8, 4)\nkeys become columns'}
					</T>
					<T x={244} y={192} size={20}>
						=
					</T>
					<T x={352} y={90} b c="violet" size={17}>
						S
					</T>
					<Cells x={262} y={106} rows={4} cols={4} cw={45} ch={43} c="violet" size={12.5} t={(i, j) => Smat[i][j]} o={() => (s >= 4 ? 1 : 0)} d={(i, j) => (s === 4 ? 0.5 + (i * 4 + j) * 0.17 : 0)} />
					<T x={352} y={298} c="muted" size={12.5}>
						{'(4, 4)\nS[i, j] = q_i · k_j'}
					</T>
					<Arr p={[448, 192, 524, 192]} w={2.6} on={s >= 5} />
					<G o={s >= 5}>
						<T x={486} y={164} c="muted" size={12.5}>
							{'÷ √8 ≈ 2.83\none number'}
						</T>
						<T x={486} y={220} c="muted" size={12.5}>
							{'softmax\neach row'}
						</T>
						<T x={622} y={90} b c="violet" size={17}>
							A
						</T>
						<Cells x={532} y={106} rows={4} cols={4} cw={45} ch={43} c="violet" size={12.5} t={(i, j) => Amat[i][j]} v={(i, j) => 10 + Number(Amat[i][j]) * 85} o={() => (s >= 5 ? 1 : 0)} d={(i) => (s === 5 ? 0.6 + i * 0.4 : 0)} />
						<T x={622} y={298} c="muted" size={12.5}>
							{'(4, 4)\neach row sums to 1'}
						</T>
					</G>
					<G o={s >= 6}>
						<T x={722} y={192} size={20}>
							·
						</T>
						<T x={762} y={122} b c="orange" size={17}>
							V
						</T>
						<Cells x={734} y={140} rows={4} cols={8} cw={7} ch={26} gap={1} c="orange" />
						<T x={762} y={258} c="muted" size={12.5}>
							(4, 8)
						</T>
						<T x={804} y={192} size={20}>
							=
						</T>
						<T x={852} y={122} b c="red" size={17}>
							Output
						</T>
						<Cells x={820} y={140} rows={4} cols={8} cw={8} ch={26} gap={1} c="red" o={() => (s >= 6 ? 1 : 0)} d={(i) => 0.5 + i * 0.3} />
						<T x={852} y={258} c="muted" size={12.5}>
							{'(N, d_v)\n= (4, 8)'}
						</T>
					</G>
					<T x={450} y={400} c="muted" size={13}>
						Numbers are from a real run (random X and W, N = 4, d = d_k = d_v = 8).
					</T>
				</G>
			</>
		);
	},
};

/* 6 ── One head, two paths ───────────────────────────────────────────────── */
const twoPaths: Scene = {
	w: 880,
	h: 400,
	caps: [
		'token vectors $x$',
		'**SCORE PATH (QK): decides WHERE each token looks.** $q_i = x_i W_Q$, $\\ k_j = x_j W_K$',
		'$q_i \\cdot k_j$ → softmax → weights $\\alpha_{ij}$',
		'the same score, written with one matrix: $\\text{score}_{ij} = x_i\\, W_Q W_K^\\top x_j^\\top = x_i\\, M_{QK}\\, x_j^\\top$. $M_{QK}$ is $d \\times d$: which features match which',
		'**VALUE PATH (OV): decides WHAT gets written.** $v_j = x_j W_V$',
		'The weights $\\alpha_{ij}$ flow down into the value path, which mixes the values: $\\sum_j \\alpha_{ij}(\\cdot)$',
		'$W_O$ writes the result to the residual: $+\\ x_i$',
		'what token $i$ receives, with one matrix: $\\sum_j \\alpha_{ij}\\, x_j W_V W_O = \\sum_j \\alpha_{ij}\\, x_j M_{OV}$. $M_{OV}$ is $d \\times d$: which features get copied',
	],
	dur: 3.8,
	draw: (s) => (
		<>
			<G o={s >= 1 ? 1 : 0.25}>
				<T x={440} y={20} b c="orange" size={16}>
					SCORE PATH (QK): decides WHERE each token looks
				</T>
			</G>
			<G o={s >= 4 ? 1 : 0.25}>
				<T x={440} y={384} b c="violet" size={16}>
					VALUE PATH (OV): decides WHAT gets written
				</T>
			</G>
			<G o={s === 3 || s === 7}>
				<rect x={208} y={52} width={104} height={164} rx={12} fill={soft('orange', 8)} stroke={hue('orange')} strokeDasharray="6 5" strokeWidth={2} />
				<T x={260} y={230} math c="orange" size={17} b>
					{'M_{QK}'}
				</T>
			</G>
			<G o={s === 7}>
				<path d="M208 276 H312 V332 H600 V276 H704 V344 H208 Z" fill={soft('violet', 8)} stroke={hue('violet')} strokeDasharray="6 5" strokeWidth={2} />
				<T x={722} y={262} math c="violet" size={17} b>
					{'M_{OV}'}
				</T>
			</G>
			<Box x={70} y={220} w={76} h={56} c="blue" math size={22} hot={s === 0}>
				x
			</Box>
			<T x={70} y={262} c="muted" size={13}>
				token vectors
			</T>
			<Arr p={[110, 206, 218, 96]} c="blue" on={s >= 1} flow={s === 1} />
			<Arr p={[110, 212, 218, 172]} c="blue" on={s >= 1} flow={s === 1} />
			<Arr p={[110, 234, 218, 298]} c="blue" on={s >= 4} flow={s === 4} />
			<G o={s >= 1}>
				<Box x={260} y={90} w={80} h={46} c="orange" math hot={s === 1}>
					W_Q
				</Box>
				<Box x={260} y={174} w={80} h={46} c="orange" math hot={s === 1}>
					W_K
				</Box>
				<T x={370} y={78} math c="orange" size={14}>
					q_i = x_iW_Q
				</T>
				<T x={370} y={188} math c="orange" size={14}>
					k_j = x_jW_K
				</T>
			</G>
			<G o={s >= 2}>
				<Arr p={[304, 92, 420, 122]} c="orange" on={s >= 2} flow={s === 2} />
				<Arr p={[304, 172, 420, 142]} c="orange" on={s >= 2} flow={s === 2} />
				<Box x={476} y={132} w={104} h={46} c="orange" math hot={s === 2}>
					q_i · k_j
				</Box>
				<Arr p={[530, 132, 606, 132]} c="orange" on={s >= 2} d={0.5} />
				<Box x={654} y={132} w={92} h={46} c="green" hot={s === 2}>
					softmax
				</Box>
			</G>
			<G o={s >= 4}>
				<Box x={260} y={304} w={80} h={46} c="violet" math hot={s === 4}>
					W_V
				</Box>
				<T x={360} y={288} math c="violet" size={14}>
					v_j = x_jW_V
				</T>
			</G>
			<G o={s >= 5}>
				<Arr p={[654, 158, 480, 278]} bend={-26} c="green" w={3} on={s >= 5} flow={s === 5} />
				<T x={636} y={226} c="green" size={14}>
					weights αᵢⱼ
				</T>
				<Arr p={[304, 304, 420, 304]} c="violet" on={s >= 5} flow={s === 5} />
				<Box x={476} y={304} w={104} h={46} c="green" math hot={s === 5}>
					{'Σ_j α_{ij} (·)'}
				</Box>
			</G>
			<G o={s >= 6}>
				<Arr p={[530, 304, 610, 304]} c="violet" on={s >= 6} flow={s === 6} />
				<Box x={652} y={304} w={80} h={46} c="violet" math hot={s === 6}>
					W_O
				</Box>
				<Arr p={[694, 304, 760, 304]} c="violet" on={s >= 6} d={0.4} flow={s === 6} />
				<Box x={800} y={304} w={76} h={46} c="grey" math>
					+ x_i
				</Box>
				<T x={800} y={342} c="muted" size={13}>
					residual
				</T>
			</G>
		</>
	),
};

/* 7 ── Many pairs, one product / freeze one, the partner compensates ─────── */
const partner: Scene = {
	w: 900,
	h: 320,
	caps: [
		'Many pairs, one product: for ANY invertible $A$, $\\ (W_Q A)(W_K A^{-\\top})^\\top = W_Q W_K^\\top$',
		'$W_Q A,\\ W_K A^{-\\top}$: same scores = same model',
		'$W_Q B,\\ W_K B^{-\\top}$: different queries and keys, identical attention: only the product is learned',
		'Freeze one, the partner compensates: need $W_Q W_K^\\top = M_{\\text{wanted}}$',
		'$W_K$ trainable: learns $W_K^\\top = W_Q^{-1} M_{\\text{wanted}}$',
		'still reachable. Needs $W_Q^{-1}$: fully works when $W_Q$ is square ($d_k = d$). Either order works, and the same holds for $W_V, W_O$.',
	],
	dur: 3.6,
	draw: (s) => {
		const rows = ['W_Q,  W_K', 'W_QA,  W_KA^{−⊤}', 'W_QB,  W_KB^{−⊤}'];
		return (
			<>
				<rect x={4} y={4} width={432} height={312} rx={12} fill="var(--fn-surface-2)" fillOpacity={0.45} stroke="var(--fn-border)" />
				<rect x={464} y={4} width={432} height={312} rx={12} fill="var(--fn-surface-2)" fillOpacity={0.45} stroke="var(--fn-border)" />
				<T x={24} y={32} a="start" b size={17}>
					Many pairs, one product
				</T>
				<T x={484} y={32} a="start" b size={17}>
					Freeze one, the partner compensates
				</T>
				{rows.map((r, i) => (
					<G key={i} o={s >= i}>
						<Box x={112} y={95 + i * 74} w={164} h={44} c="orange" math hot={s === i}>
							{r}
						</Box>
						<Arr p={[198, 95 + i * 74, 308, 160 + i * 9]} c="orange" w={2.4} on={s >= i} flow={s === i} />
					</G>
				))}
				<Box x={358} y={169} w={92} h={56} c="orange" math size={20} hot={s <= 2}>
					{'M_{QK}'}
				</Box>
				<G o={s >= 1}>
					<T x={358} y={222} size={14}>
						{'same scores\n= same model'}
					</T>
				</G>
				<G o={s >= 2} d={0.6}>
					<T x={24} y={290} a="start" c="muted" size={13}>
						different queries and keys, identical attention
					</T>
				</G>

				<G o={s >= 3}>
					<Box x={570} y={108} w={120} h={58} c="orange" frozen b size={15}>
						{'W_Q\nFROZEN'}
					</Box>
					<Arr p={[633, 112, 752, 158]} c="orange" w={2.4} on={s >= 3} />
					<Box x={808} y={169} w={106} h={56} c="green" math size={18} dash={s < 5} hot={s === 5}>
						{'M_{wanted}'}
					</Box>
				</G>
				<G o={s >= 4}>
					<rect className={`fk-box${s === 4 ? ' is-hot' : ''}`} x={510} y={201} width={120} height={58} rx={6} fill={s >= 5 ? soft('green', 28) : soft('orange', 14)} stroke={hue(s >= 5 ? 'green' : 'orange')} strokeWidth={2} />
					<T x={570} y={230} size={15}>
						{'W_K\ntrainable'}
					</T>
					<T x={570} y={276} c="green" size={14}>
						learns
					</T>
					<Arr p={[633, 226, 752, 180]} c={s >= 5 ? 'green' : 'orange'} w={2.4} on={s >= 4} flow={s >= 4} />
				</G>
				<G o={s >= 5}>
					<T x={808} y={218} c="green" b size={14}>
						still reachable
					</T>
				</G>
			</>
		);
	},
};

/* 8 ── A frozen, non-square W_Q has blind directions ─────────────────────── */
const windowScene: Scene = {
	w: 900,
	h: 430,
	caps: [
		'token features: the only difference between "it" and "they" is **plural**',
		'frozen $W_Q$ (3 × 2): plural row = 0, outside the window',
		'queries $q = x W_Q$: IDENTICAL',
		'attention, whatever $W_K$ learns: same query → same scores → same weights: the rule "it→trophy, they→keys" is impossible',
		'Square frozen $W_Q$ (3 × 3), $d_k = d$: an invertible matrix has no blind direction, so the trainable $W_K$ can learn the rule.',
		'Random frozen $W_Q$ (3 × 2): still one blind direction, [1, 1, −1], but "plural" is not along it. With random weights the needed difference is usually only partly blind, so the loss is small, not total.',
	],
	dur: 4,
	draw: (s) => {
		const X = [
			[1, 0, 0],
			[1, 0, 1],
		];
		const W = [
			[1, 0],
			[0, 1],
			[0, 0],
		];
		const fc: Hue[] = ['blue', 'violet', 'red'];
		const fn = ['pronoun', 'noun', 'plural'];
		return (
			<>
				<T x={12} y={18} a="start" b size={17}>
					When dₖ &lt; d, a frozen W_Q has blind directions
				</T>
				<T x={150} y={56} c="muted" size={14}>
					token features
				</T>
				{fn.map((f, j) => (
					<T key={f} x={96 + j * 54} y={86} c={fc[j]} size={13}>
						{f}
					</T>
				))}
				<T x={58} y={123} a="end">
					"it"
				</T>
				<T x={58} y={167} a="end">
					"they"
				</T>
				<Cells x={70} y={102} rows={2} cols={3} cw={54} ch={44} t={(i, j) => String(X[i][j])} cc={(_, j) => fc[j]} v={(i, j) => (X[i][j] ? 60 : 8)} size={16} />
				<rect className="fk-box" x={176} y={100} width={58} height={92} rx={5} fill="none" stroke={hue('red')} strokeWidth={2.5} strokeOpacity={s === 0 ? 1 : 0} />
				<T x={150} y={212} c="red" size={14}>
					only difference: plural
				</T>

				<Arr p={[244, 146, 286, 146]} w={2.6} on={s >= 1} />
				<G o={s >= 1}>
					<T x={400} y={56} size={14}>
						frozen W_Q (3 × 2)
					</T>
					{fn.map((f, i) => (
						<T key={f} x={346} y={96 + i * 40} a="end" c={fc[i]} size={13}>
							{f}
						</T>
					))}
					<Cells x={356} y={76} rows={3} cols={2} cw={46} ch={40} cc={(i) => (i === 2 ? 'grey' : 'orange')} t={(i, j) => String(W[i][j])} v={(i, j) => (i === 2 ? 30 : W[i][j] ? 45 : 14)} size={16} />
					<rect x={357} y={157} width={90} height={38} fill="url(#fk-hatch)" />
					<T x={400} y={216} c="red" size={14}>
						{'plural row = 0:\noutside the window'}
					</T>
				</G>

				<Arr p={[462, 146, 504, 146]} w={2.6} on={s >= 2} />
				<G o={s >= 2}>
					<T x={590} y={56} size={14}>
						queries q = x W_Q
					</T>
					<T x={530} y={123} a="end" math>
						{'q_{it}'}
					</T>
					<T x={540} y={167} a="end" math>
						{'q_{they}'}
					</T>
					<Cells x={546} y={102} rows={2} cols={2} cw={46} ch={44} c="orange" t={(_, j) => (j === 0 ? '1' : '0')} v={(_, j) => (j === 0 ? 55 : 10)} size={16} />
					<T x={592} y={212} c="red" b size={16}>
						IDENTICAL
					</T>
				</G>

				<Arr p={[650, 146, 684, 146]} w={2.6} on={s >= 3} />
				<G o={s >= 3}>
					<T x={796} y={56} size={14}>
						attention, whatever W_K learns
					</T>
					<T x={768} y={86} size={13}>
						trophy
					</T>
					<T x={848} y={86} size={13}>
						keys
					</T>
					<T x={722} y={123} a="end" size={14}>
						"it"
					</T>
					<T x={722} y={167} a="end" size={14}>
						"they"
					</T>
					<Cells x={728} y={102} rows={2} cols={2} cw={80} ch={44} c="green" t={(_, j) => (j === 0 ? 'w' : '1 − w')} v={(_, j) => (j === 0 ? 55 : 22)} size={15} />
					<T x={786} y={224} c="red" size={13}>
						{'same query → same scores\n→ same weights: the rule\n"it→trophy, they→keys" is impossible'}
					</T>
				</G>

				<G o={s >= 4}>
					<rect className={`fk-box${s === 4 ? ' is-hot' : ''}`} x={8} y={262} width={430} height={158} rx={12} fill={soft('green', 7)} stroke={hue('green')} strokeOpacity={0.5} />
					<T x={28} y={288} a="start" b>
						Square frozen W_Q (3 × 3), dₖ = d
					</T>
					<T x={96} y={328} a="end" math>
						{'q_{it}'}
					</T>
					<T x={106} y={366} a="end" math>
						{'q_{they}'}
					</T>
					<Cells x={114} y={310} rows={2} cols={3} cw={42} ch={38} c="orange" t={(i, j) => String(X[i][j])} v={(i, j) => (X[i][j] ? 55 : 10)} />
					<T x={262} y={348} a="start" c="green" b>
						→ different
					</T>
				</G>
				<G o={s >= 5}>
					<rect className={`fk-box${s === 5 ? ' is-hot' : ''}`} x={460} y={262} width={432} height={158} rx={12} fill={soft('green', 7)} stroke={hue('green')} strokeOpacity={0.5} />
					<T x={480} y={288} a="start" b size={14}>
						Random frozen W_Q (3 × 2): rows [1, 0], [0, 1], [1, 1]
					</T>
					<T x={548} y={328} a="end" math>
						{'q_{it}'}
					</T>
					<T x={558} y={366} a="end" math>
						{'q_{they}'}
					</T>
					<Cells
						x={566}
						y={310}
						rows={2}
						cols={2}
						cw={42}
						ch={38}
						c="orange"
						t={(i, j) => String(
							[
								[1, 0],
								[2, 1],
							][i][j],
						)}
						v={(i, j) => (i === 0 && j === 1 ? 10 : i === 1 && j === 0 ? 75 : 50)}
					/>
					<T x={672} y={348} a="start" c="green" b>
						→ different
					</T>
				</G>
			</>
		);
	},
};

/* 9 ── Who can repair a frozen path ──────────────────────────────────────── */
function Stack({ x, title, tc, frozen }: { x: number; title: string; tc: Hue; frozen: 'score' | 'value' }) {
	const L = [
		{ n: 'layer L+1', y: 100 },
		{ n: 'layer L', y: 218 },
		{ n: 'layer L−1', y: 336 },
	];
	return (
		<g transform={`translate(${x} 0)`}>
			<T x={225} y={16} b c={tc} size={16}>
				{title}
			</T>
			<line x1={44} y1={40} x2={44} y2={462} stroke="var(--fn-border-strong)" strokeWidth={6} strokeLinecap="round" />
			<T x={26} y={250} c="muted" size={12.5} rot={-90}>
				residual stream x
			</T>
			<T x={225} y={40} c="muted" size={13}>
				readout / output
			</T>
			{L.map((l, i) => (
				<g key={l.n}>
					<line x1={47} y1={l.y} x2={84} y2={l.y} stroke="var(--fn-border-strong)" strokeWidth={2.5} />
					<rect x={84} y={l.y - 42} width={282} height={80} rx={6} fill="var(--fn-surface-2)" fillOpacity={0.5} stroke="var(--fn-border-strong)" />
					<T x={92} y={l.y - 32} a="start" c="muted" size={12}>
						{l.n}
					</T>
					<Box x={156} y={l.y + 5} w={118} h={50} c="orange" size={13} frozen={i === 1 && frozen === 'score'} b={i === 1 && frozen === 'score'}>
						{i === 1 && frozen === 'score' ? 'FROZEN\nscore path (QK)' : 'score\npath (QK)'}
					</Box>
					<Box x={294} y={l.y + 5} w={118} h={50} c="violet" size={13} frozen={i === 1 && frozen === 'value'} b={i === 1 && frozen === 'value'}>
						{i === 1 && frozen === 'value' ? 'FROZEN\nvalue path (OV)' : 'value\npath (OV)'}
					</Box>
				</g>
			))}
			<Box x={225} y={436} w={282} h={42} c="grey" size={14}>
				embeddings
			</Box>
		</g>
	);
}
const X = ({ x, y, on }: { x: number; y: number; on: boolean }) => (
	<G o={on} d={0.4}>
		<T x={x} y={y} c="red" b size={22}>
			✗
		</T>
	</G>
);
const repairs: Scene = {
	w: 920,
	h: 470,
	caps: [
		'Score path of layer L is frozen. Value path of layer L is frozen.',
		'① Embeddings: change the input $x$, so even a fixed $W_Q W_K^\\top$ gives new scores.',
		'② Value path of layer L−1: writes features into $x$ that the frozen scores can use.',
		"✗ Value path of layer L: comes after the softmax; it can't change which tokens were picked.",
		"✗ Layer L+1: can't change layer L's weights either…",
		'③ …but its own attention can REDO the lookup (takes over the job, does not repair the pattern).',
		'① Layer L+1 (and every later layer): reads what was written and can learn to undo the fixed map $W_V W_O$.',
		'② Readout: one more trainable linear map that can undo it.',
		'✗ Score path of layer L: only chooses WHERE to look; it never touches the vectors that get written.',
		'Rule: a frozen SCORE path is repaired from BELOW (anything that changes its input $x$). A frozen VALUE path is repaired from ABOVE (anything that reads its output). In both cases, the partner matrix on the same path repairs it first, if it is trainable. The two paths of the same layer never repair each other.',
	],
	dur: [2.5, 4, 4, 4, 3.5, 4, 4, 3.5, 4, 7],
	draw: (s) => {
		const left = s <= 5 || s === 9;
		const right = s === 0 || s >= 6;
		const R = 468;
		return (
			<>
				<G o={left ? 1 : 0.35}>
					<Stack x={0} title="Score path of layer L is frozen" tc="orange" frozen="score" />
					<Arr p={[366, 436, 217, 236]} bend={-46} c="green" w={3.2} on={s >= 1} flow={s === 1} />
					<G o={s >= 1}>
						<Num x={386} y={404} n="1" c="green" hot={s === 1} />
					</G>
					<Arr p={[294, 316, 196, 250]} bend={-12} c="green" w={3.2} on={s >= 2} flow={s === 2} />
					<G o={s >= 2}>
						<Num x={228} y={286} n="2" c="green" hot={s === 2} />
					</G>
					<Arr p={[235, 218, 216, 218]} c="red" w={3} on={s >= 3} />
					<X x={226} y={192} on={s >= 3} />
					<Arr p={[156, 131, 156, 196]} c="red" w={3} on={s >= 4} />
					<X x={176} y={156} on={s >= 4} />
					<G o={s >= 5}>
						<Num x={66} y={122} n="3" c="blue" hot={s === 5} />
						<rect className={`fk-box${s === 5 ? ' is-hot' : ''}`} x={94} y={77} width={124} height={56} rx={8} fill="none" stroke={hue('blue')} strokeWidth={3} />
					</G>
				</G>
				<G o={right ? 1 : 0.35}>
					<Stack x={R} title="Value path of layer L is frozen" tc="violet" frozen="value" />
					<Arr p={[R + 294, 131, R + 294, 196]} c="green" w={3.2} on={s >= 6} flow={s === 6} />
					<G o={s >= 6}>
						<Num x={R + 318} y={156} n="1" c="green" hot={s === 6} />
					</G>
					<Arr p={[R + 285, 42, R + 356, 222]} bend={64} c="green" w={3.2} on={s >= 7} flow={s === 7} />
					<G o={s >= 7}>
						<Num x={R + 418} y={112} n="2" c="green" hot={s === 7} />
					</G>
					<Arr p={[R + 215, 218, R + 234, 218]} c="red" w={3} on={s >= 8} />
					<X x={R + 226} y={192} on={s >= 8} />
				</G>
			</>
		);
	},
};

/* 10 ── Causal mask, step by step ────────────────────────────────────────── */
const TOK = ['The', 'cat', 'sat'];
const S0 = [
	['0.71', '0.00', '0.71'],
	['0.00', '0.71', '0.71'],
	['0.71', '0.71', '1.41'],
];
const P0 = [
	['1.00', '0', '0'],
	['0.33', '0.67', '0'],
	['0.25', '0.25', '0.50'],
];
const mask: Scene = {
	w: 900,
	h: 330,
	caps: [
		'1. scores $QK^\\top/\\sqrt{d_k}$: rows = queries, columns = keys',
		'2. add the mask $M$: −∞ above the diagonal: the future',
		'3. softmax, row by row: "The"',
		'3. softmax, row by row: "cat"',
		'3. softmax, row by row: "sat"',
		'$e^{-\\infty} = 0$: the future gets no weight, and each row sums to 1',
	],
	dur: [3, 3.6, 2.4, 2.4, 2.4, 4],
	draw: (s) => {
		const grid = (x: number) => (
			<>
				{TOK.map((t, i) => (
					<g key={t}>
						<T x={x + 34 + i * 68} y={62} c="muted" size={14}>
							{t}
						</T>
						<T x={x - 8} y={112 + i * 68} a="end" c="muted" size={14}>
							{t}
						</T>
					</g>
				))}
			</>
		);
		const row = s - 2;
		return (
			<>
				<T x={142} y={22} b size={16}>
					1. scores
				</T>
				{grid(40)}
				<Cells x={40} y={78} rows={3} cols={3} cw={68} c="blue" t={(i, j) => S0[i][j]} v={() => 24} size={16} />
				<T x={142} y={304} c="muted" size={13}>
					rows = queries, columns = keys
				</T>
				<Arr p={[254, 180, 296, 180]} w={2.8} on={s >= 1} />
				<G o={s >= 1}>
					<T x={442} y={22} b size={16}>
						2. add the mask M
					</T>
					{grid(340)}
					<Cells x={340} y={78} rows={3} cols={3} cw={68} cc={(i, j) => (j > i ? 'red' : 'grey')} t={(i, j) => (j > i ? '−∞' : '0')} v={(i, j) => (j > i ? 30 : 12)} o={() => (s >= 1 ? 1 : 0)} d={(i, j) => (s === 1 ? (j > i ? 0.9 + (j + i) * 0.2 : 0.2) : 0)} size={17} />
					<T x={442} y={304} c="red" size={13}>
						−∞ above the diagonal: the future
					</T>
				</G>
				<Arr p={[554, 180, 596, 180]} w={2.8} on={s >= 2} />
				<G o={s >= 2}>
					<T x={742} y={22} b size={16}>
						3. softmax, row by row
					</T>
					{grid(640)}
					<Cells x={640} y={78} rows={3} cols={3} cw={68} c="green" t={(i, j) => P0[i][j]} v={(i, j) => (j > i ? 3 : 8 + Number(P0[i][j]) * 70)} o={(i) => (row >= i ? 1 : 0)} d={(_, j) => 0.3 + j * 0.2} size={16} />
				</G>
				{[0, 1, 2].map((i) => (
					<g key={i}>
						<G o={row >= i} d={0.8}>
							<T x={852} y={112 + i * 68} a="start" c="muted" size={13}>
								Σ = 1
							</T>
						</G>
						{[40, 340, 640].map((x) => (
							<rect key={x} className="fk-box" x={x} y={78 + i * 68} width={204} height={68} rx={4} fill="none" stroke="var(--fn-accent)" strokeWidth={3} strokeOpacity={row === i ? 1 : 0} />
						))}
					</g>
				))}
				<G o={s >= 5}>
					<T x={742} y={304} c="muted" size={13}>
						the future gets no weight
					</T>
				</G>
			</>
		);
	},
};

/* 11 ── Additive, dot product, scaled dot product ────────────────────────── */
const scoring: Scene = {
	w: 930,
	h: 520,
	caps: [
		'**Additive** (Bahdanau et al. 2014): $w^\\top \\tanh(W_1 q + W_2 k)$, a small neural net per pair',
		'**Additive**: extra parameters $W_1, W_2, w$; one hidden vector per pair: no single matrix multiply; works fine at large $d_k$ (beats UNscaled dot)',
		'**Dot product** (Luong et al. 2015): $q \\cdot k$',
		'**Dot product**: no extra parameters, one matrix multiply $QK^\\top$, but at large $d_k$ scores spread $\\pm\\sqrt{d_k}$ → softmax saturates',
		'**Scaled dot product** (Vaswani et al. 2017): $q \\cdot k/\\sqrt{d_k}$',
		'**Scaled dot product**: variance 1 → softmax stays soft. Dividing by $\\sqrt{d_k}$ targets exactly that weakness, so the scaled dot product is fast AND stable.',
	],
	dur: [4, 5, 3.5, 5, 3.5, 6],
	draw: (s) => {
		const cards = [
			{ x: 6, t: 'Additive', by: 'Bahdanau et al. 2014' },
			{ x: 316, t: 'Dot product', by: 'Luong et al. 2015' },
			{ x: 626, t: 'Scaled dot product', by: 'Vaswani et al. 2017' },
		];
		const rows: [string, boolean, string][][] = [
			[
				['extra parameters', false, 'yes: W₁, W₂, w'],
				['all N×N pairs', false, 'one hidden vector per pair:\nno single matrix multiply'],
				['large dₖ', true, 'works fine\n(beats UNscaled dot)'],
			],
			[
				['extra parameters', true, 'none'],
				['all N×N pairs', true, 'one matrix multiply QKᵀ'],
				['large dₖ', false, 'scores spread ±√dₖ\n→ softmax saturates'],
			],
			[
				['extra parameters', true, 'none'],
				['all N×N pairs', true, 'one matrix multiply QKᵀ'],
				['large dₖ', true, 'variance 1\n→ softmax stays soft'],
			],
		];
		return (
			<>
				{cards.map((k, n) => {
					const g = s >= n * 2;
					const r = s >= n * 2 + 1;
					const now = Math.floor(s / 2) === n;
					const cx = k.x + 149;
					return (
						<G key={k.t} o={g ? 1 : 0.25}>
							<rect className="fk-box" x={k.x} y={6} width={298} height={508} rx={12} fill="var(--fn-surface-2)" fillOpacity={0.45} stroke={now ? 'var(--fn-accent)' : 'var(--fn-border)'} strokeWidth={now ? 2.5 : 1} />
							<T x={cx} y={32} b size={18}>
								{k.t}
							</T>
							<T x={cx} y={56} c="muted" size={13}>
								{k.by}
							</T>
							<Box x={cx - 80} y={306} w={42} h={36} c="orange" math size={18}>
								q
							</Box>
							<Box x={cx + 80} y={306} w={42} h={36} c="blue" math size={18}>
								k
							</Box>
							{n === 0 ? (
								<>
									<Arr p={[cx - 80, 286, cx - 80, 266]} on={g} flow={s === 0} />
									<Arr p={[cx + 80, 286, cx + 80, 266]} on={g} flow={s === 0} />
									<Box x={cx - 80} y={246} w={56} h={36} c="violet" math>
										W_1q
									</Box>
									<Box x={cx + 80} y={246} w={56} h={36} c="violet" math>
										W_2k
									</Box>
									<Arr p={[cx - 60, 226, cx - 24, 206]} on={g} d={0.4} />
									<Arr p={[cx + 60, 226, cx + 24, 206]} on={g} d={0.4} />
									<Box x={cx} y={186} w={92} h={36} c="violet">
										add, tanh
									</Box>
									<Arr p={[cx, 167, cx, 150]} on={g} d={0.8} />
									<Box x={cx} y={131} w={70} h={34} c="violet" math>
										w^⊤(·)
									</Box>
									<Arr p={[cx, 113, cx, 102]} on={g} d={1} />
									<T x={cx + 98} y={186} c="violet" size={12.5}>
										{'a small\nneural net\nper pair'}
									</T>
								</>
							) : (
								<>
									<Arr p={[cx - 68, 286, cx - 20, 212]} on={g} flow={s === n * 2} />
									<Arr p={[cx + 68, 286, cx + 20, 212]} on={g} flow={s === n * 2} />
									<Box x={cx} y={190} w={n === 1 ? 110 : 146} h={38} c="green" math>
										{n === 1 ? 'Σ_m q_mk_m' : 'Σ_m q_mk_m / √d_k'}
									</Box>
									<Arr p={[cx, 170, cx, 104]} on={g} d={0.4} flow={s === n * 2} />
								</>
							)}
							<Box x={cx} y={85} w={64} h={30} c="green" size={14}>
								score
							</Box>
							{rows[n].map(([lab, ok, txt], i) => (
								<G key={lab} o={r} d={i * 0.45}>
									<line x1={k.x + 14} y1={340 + i * 58} x2={k.x + 284} y2={340 + i * 58} stroke="var(--fn-border)" />
									<T x={k.x + 16} y={368 + i * 58} a="start" c="muted" size={12}>
										{lab}
									</T>
									<T x={k.x + 124} y={368 + i * 58} c={ok ? 'green' : 'red'} b size={16}>
										{ok ? '✓' : '✗'}
									</T>
									<T x={k.x + 137} y={368 + i * 58} a="start" size={11.5}>
										{txt}
									</T>
								</G>
							))}
						</G>
					);
				})}
			</>
		);
	},
};

const scenes = { trophy, paths, history, lookup, shapes, twoPaths, partner, window: windowScene, repairs, mask, scoring };

export default function Lesson1({ scene, ...rest }: FigureProps & { scene: keyof typeof scenes }) {
	return <FigurePlayer scene={scenes[scene]} {...rest} />;
}
