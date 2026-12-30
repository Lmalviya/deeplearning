/** Animations for the RoPE page. Labels and numbers come from the note's own figures. */
import FigurePlayer, { type FigureProps } from './FigurePlayer';
import { Arr, Box, Cells, G, Panel, T, hue, type Hue, type Scene } from './kit';
import { Arc, Curve, DEG, Dial, Hand, Line, at, sample } from './plots';

/* 1 ── only the gap is left ─────────────────────────────────────────────── */
// [rotation of the query, rotation of the key]
const ROT: [number, number][] = [[0, 0], [20, 20], [30, 20], [1010, 1000], [70, 20]];
const onlyTheGap: Scene = {
	w: 940,
	h: 380,
	dur: [3.4, 3.8, 4, 4.6, 4.6],
	caps: [
		'Before any rotation, the angle between the query and the key is 80°. One position will be a 10° rotation.',
		'Key at 2, query at 3. First the 20° they **both** rotate: turning two arrows together leaves the angle at 80°.',
		'Then the query’s extra 10°. Only this part changes the angle: 70°.',
		'Key at 100, query at 101: 1000° and 1010°. Both arrows spin and point somewhere else, but the angle is again 70°. Same gap, same angle.',
		'Key at 2, query at 7: the gap is 5 steps, and the angle is 30°. A different gap, a different angle.',
	],
	draw: (s) => {
		const [q, k] = ROT[s];
		const cx = 190;
		const cy = 186;
		const R = 140;
		const ang = 80 + k - q;
		const c: Hue = s < 2 ? 'violet' : s === 4 ? 'red' : 'green';
		const rows: [string, string, string, string, string, Hue][] = [
			['before any rotation', '0°', '0°', '–', '80°', 'violet'],
			['key at 2, query at 3', '3 × 10° = 30°', '2 × 10° = 20°', '1 step', '70°', 'green'],
			['key at 100, query at 101', '101 × 10° = 1010°', '100 × 10° = 1000°', '1 step', '70°', 'green'],
			['key at 2, query at 7', '7 × 10° = 70°', '2 × 10° = 20°', '5 steps', '30°', 'red'],
		];
		const done = [0, 0, 1, 2, 3][s];
		const [qx, qy] = at(cx, cy, R + 24, 20 + q);
		const [kx, ky] = at(cx, cy, R + 20, 100 + k);
		const [ax, ay] = at(cx, cy, 72, 20 + q + ang / 2);
		return (
			<>
				<Dial x={cx} y={cy} r={R} />
				<Hand x={cx} y={cy} r={R} deg={20} c="grey" w={2} dash o={s ? 0.6 : 0} />
				<Hand x={cx} y={cy} r={R} deg={100} c="grey" w={2} dash o={s ? 0.6 : 0} />
				<Arc x={cx} y={cy} r={48} from={20 + q} len={ang} c={c} w={4} />
				<Hand x={cx} y={cy} r={R} deg={20 + q} c="blue" w={4} slow={s >= 3} />
				<Hand x={cx} y={cy} r={R} deg={100 + k} c="orange" w={4} slow={s >= 3} />
				<g key={s}>
					<T x={qx} y={qy} c="blue" b>query</T>
					<T x={kx} y={ky} c="orange" b>key</T>
					<T x={ax} y={ay} c={c} b size={18}>{`${ang}°`}</T>
				</g>
				{['', 'query rotates', 'key rotates', 'gap', 'angle'].map((h, i) => (
					<T key={i} x={[400, 588, 722, 822, 888][i]} y={62} a={i ? 'middle' : 'start'} c={i === 1 ? 'blue' : i === 2 ? 'orange' : 'muted'} size={13}>{h}</T>
				))}
				{rows.map((r, i) => (
					<G key={r[0]} o={done >= i}>
						<Panel x={388} y={80 + i * 62} w={540} h={52} c={done === i ? r[5] : 'grey'} hot={done === i} />
						<T x={400} y={106 + i * 62} a="start" size={13} b>{r[0].replace(', ', ',\n')}</T>
						<T x={588} y={106 + i * 62} size={13} c="blue">{r[1]}</T>
						<T x={722} y={106 + i * 62} size={13} c="orange">{r[2]}</T>
						<T x={822} y={106 + i * 62} size={13.5}>{r[3]}</T>
						<T x={888} y={106 + i * 62} size={18} b c={r[5]}>{r[4]}</T>
					</G>
				))}
			</>
		);
	},
};

/* 2 ── the score, opened ────────────────────────────────────────────────── */
type Piece = [string, Hue, number?];
const chain = (x: number, y: number, ps: (Piece | '(' | ')')[]) => {
	let cx = x;
	return ps.map((p, i) => {
		if (typeof p === 'string') {
			cx += 16;
			return <T key={i} x={cx - 8} y={y} size={24}>{p}</T>;
		}
		const w = p[2] ?? 60;
		cx += w + 6;
		return <Box key={i} x={cx - w / 2 - 6} y={y} w={w} h={38} c={p[1]} math size={16}>{p[0]}</Box>;
	});
};
const scoreOpened: Scene = {
	w: 960,
	h: 660,
	dur: 3.8,
	caps: [
		'**Forward.** Project, as in ordinary attention: $q_i = x_i W_Q$, $k_j = x_j W_K$',
		'Rotate each one by its own position: one side knows only $i$, the other only $j$',
		'Score with the ordinary dot product: one number',
		'**Backward.** Put in what each part is made of. The score is query times key, as always.',
		'Open both. The transpose swaps the order.',
		'Move the brackets: the two rotations are now neighbours. This is where $i$ and $j$ finally meet.',
		'Join the rotations. Forward $i$ steps, back $j$ steps: only the gap is left.',
		'Open the projections: the gap sits between the two learned matrices',
		'**Wrong order:** rotate first, then project. The learned matrices stand between the rotations, so they can’t join.',
	],
	draw: (s) => {
		const X = [130, 262, 388, 520, 656];
		const line = (y: number, n: string, c: Hue, k: string, l: string, w: string) => (
			<g>
				<T x={12} y={y} a="start" c={c} b size={14}>{`${n}\ntoken`}</T>
				<Box x={X[0]} y={y} w={74} h={42} math>{`x_${l}`}</Box>
				<T x={X[0]} y={y + 32} c="muted" size={11.5}>{'1 × d_{model}'}</T>
				<Box x={X[1]} y={y} w={74} h={42} c="tan" math>{w}</Box>
				<T x={X[1]} y={y + 32} c="muted" size={11.5}>{'d_{model} × d, learned'}</T>
				<Arr p={[170, y, 222, y]} on={s >= 0} flow={s === 0} />
				<Arr p={[302, y, 348, y]} on flow={s === 0} />
				<Box x={X[2]} y={y} w={74} h={42} c={c} math>{`${k}_${l}`}</Box>
				<T x={X[2]} y={y + 32} c="muted" size={11.5}>1 × d</T>
				<Arr p={[428, y, 476, y]} on={s >= 1} flow={s === 1} />
				<Arr p={[564, y, 614, y]} on={s >= 1} d={0.4} flow={s === 1} />
				<G o={s >= 1}>
					<Box x={X[3]} y={y} w={82} h={42} c="violet" math hot={s === 1}>{`R_${l}`}</Box>
					<T x={X[3]} y={y + 32} c="muted" size={11.5}>d × d, fixed</T>
					<Box x={X[4]} y={y} w={74} h={42} c={c} math>{`${k}′_${l}`}</Box>
					<T x={X[4]} y={y + 32} c="muted" size={11.5}>1 × d, rotated</T>
				</G>
				<Arr p={[698, y, 778, y < 100 ? 98 : 122]} on={s >= 2} flow={s === 2} />
			</g>
		);
		const rows: [string, (Piece | '(' | ')')[], string][] = [
			['the score', [['q′_i', 'blue'], ['k′_j^⊤', 'orange']], 'query times key, as always'],
			['open both', ['(', ['q_i', 'blue'], ['R_i', 'violet'], ')', '(', ['R_j^⊤', 'violet'], ['k_j^⊤', 'orange'], ')'], 'the transpose swaps the order'],
			['move the brackets', [['q_i', 'blue'], '(', ['R_i', 'violet'], ['R_j^⊤', 'violet'], ')', ['k_j^⊤', 'orange']], 'the two rotations are now neighbours'],
			['join the rotations', [['q_i', 'blue'], ['R_{i−j}', 'red', 96], ['k_j^⊤', 'orange']], 'forward i steps, back j steps:\nonly the gap is left'],
			['open the projections', [['x_i', 'grey'], ['W_Q', 'tan'], ['R_{i−j}', 'red', 96], ['W_K^⊤', 'tan'], ['x_j^⊤', 'grey']], 'the gap sits between the\ntwo learned matrices'],
		];
		return (
			<>
				<T x={12} y={14} a="start" b>FORWARD: what the model computes</T>
				{line(64, 'query', 'blue', 'q', 'i', 'W_Q')}
				{line(152, 'key', 'orange', 'k', 'j', 'W_K')}
				<G o={s >= 2} d={0.4}>
					<Box x={852} y={110} w={140} h={50} c="red" math size={18} hot={s === 2}>{'q′_i k′_j^⊤'}</Box>
					<T x={852} y={148} c="muted" size={12}>score, one number</T>
				</G>
				<Line p={[12, 206, 948, 206]} o={0.5} />
				<G o={s >= 3}>
					<T x={12} y={228} a="start" b>BACKWARD: put in what each part is made of</T>
				</G>
				{rows.map(([n, ps, why], i) => (
					<G key={n} o={s >= 3 + i} y={s >= 3 + i ? 0 : -14}>
						<T x={12} y={268 + i * 54} a="start" c="muted" size={14}>{n}</T>
						{chain(190, 268 + i * 54, ps)}
						<T x={660} y={268 + i * 54} a="start" size={13.5}>{why}</T>
					</G>
				))}
				<Line p={[12, 520, 948, 520]} o={0.5} />
				<G o={s >= 8}>
					<T x={12} y={544} a="start" b c="red">WRONG ORDER: rotate first, then project</T>
					<T x={12} y={592} a="start" c="muted" size={14}>the score</T>
					{chain(190, 592, [['x_i', 'grey'], ['R_i', 'violet'], ['W_Q', 'tan'], ['W_K^⊤', 'tan'], ['R_j^⊤', 'violet'], ['x_j^⊤', 'grey']])}
					<T x={660} y={592} a="start" size={13.5}>{"the learned matrices stand between\nthe rotations, so they can't join"}</T>
				</G>
			</>
		);
	},
};

/* 3 ── a head: one block per pair ───────────────────────────────────────── */
const PC: Hue[] = ['blue', 'green', 'orange', 'red'];
const blockDiagonal: Scene = {
	w: 1010,
	h: 420,
	dur: 3,
	caps: [
		'One pair of numbers is rotated by a 2 × 2 matrix, $R(a)$ with $a = \\theta \\times$ position',
		'A head with $d = 8$: split the query into four pairs',
		'Pair 1 meets only block 1, which rotates by $\\theta_1 \\times$ position',
		'Pair 2 meets only block 2, with its own angle $\\theta_2 \\times$ position',
		'Pair 3 meets only block 3',
		'Pair 4 meets only block 4. Everywhere else there are zeros, and they keep the pairs apart.',
		'So each block does what one pair did, and the score is the sum over the pairs',
	],
	draw: (s) => {
		const X = 262;
		const Y = 92;
		const c = 38;
		const seen = (b: number) => s >= 2 + b;
		return (
			<>
				<T x={12} y={16} a="start" b>one pair: 2 × 2</T>
				<Cells x={14} y={92} rows={2} cols={2} cw={78} ch={56} c="violet" size={16} t={(i, j) => (i === j ? 'cos a' : i ? '−sin a' : 'sin a')} />
				<T x={92} y={224} c="muted" size={13}>R(a),  a = θ × position</T>
				<G o={s >= 1}>
					<T x={X} y={16} a="start" b>a head with d = 8: four pairs, four blocks</T>
					<Cells x={X} y={42} rows={1} cols={8} cw={c} ch={34} cc={(_, j) => PC[j >> 1]} t={(_, j) => `q_${j + 1}`} v={(_, j) => (s >= 2 && s <= 5 && j >> 1 !== s - 2 ? 8 : 32)} />
					<T x={X + 8 * c + 10} y={59} a="start" c="muted" size={13}>q, 1 × 8</T>
				</G>
				<Cells
					x={X}
					y={Y}
					rows={8}
					cols={8}
					cw={c}
					size={12.5}
					cc={(i, j) => (i >> 1 === j >> 1 ? PC[i >> 1] : 'grey')}
					v={(i, j) => (i >> 1 === j >> 1 ? 30 : 2)}
					t={(i, j) => (i >> 1 !== j >> 1 ? '0' : i === j ? 'cos' : j > i ? 'sin' : '−sin')}
					o={(i, j) => (i >> 1 === j >> 1 ? (seen(i >> 1) ? 1 : 0) : s >= 5 ? 0.45 : s >= 2 ? 0.2 : 0)}
				/>
				{PC.map((k, b) => (
					<G key={k} o={seen(b)}>
						<T x={X + 8 * c + 10} y={Y + (2 * b + 1) * c} a="start" c={k} b size={13.5}>{`angle θ_${b + 1} × position`}</T>
					</G>
				))}
				<G o={s >= 6}>
					<T x={740} y={16} a="start" b>why the proof still works</T>
					<T x={740} y={76} a="start" size={13.5}>{'Each pair meets only its own block;\nthe zeros keep the pairs apart.\n\nSo each block does what one pair did:'}</T>
					{PC.map((k, b) => (
						<T key={k} x={740} y={152 + b * 32} a="start" math c={k} size={15}>{`R(θ_${b + 1}i) R(θ_${b + 1}j)^⊤ = R(θ_${b + 1}(i − j))`}</T>
					))}
					<T x={740} y={300} a="start" size={13.5}>The score is the sum over the pairs.</T>
				</G>
			</>
		);
	},
};

/* 4 ── four speeds ──────────────────────────────────────────────────────── */
const GAPS = [0, 1, 1, 44, 44];
const pairsAndSpeeds: Scene = {
	w: 980,
	h: 370,
	dur: [3, 3.4, 4, 4.4, 4.4],
	caps: [
		'A query of 8 numbers, split into four pairs. Each pair is ten times slower than the one before.',
		'**Gap 1:** the fast pairs move, by 57° and 5.7°',
		'The two slow pairs have hardly moved: for them, gap 1 looks like gap 0',
		'**Gap 44:** the fastest pair makes 7 circles plus 1°, and is back where it started. The next two have clearly moved.',
		'So the fastest pair can’t tell gap 44 from gap 0, and the slowest has hardly started. No single pair reads every gap, but together they can.',
	],
	draw: (s) => {
		const g = GAPS[s];
		const one: [string, boolean][] = [['57°', true], ['5.7°', true], ['0.6°', false], ['0.06°', false]];
		const two: [string, boolean][] = [['7 circles + 1°', false], ['252°', true], ['25°', true], ['2.5°', false]];
		const sp: [string, string][] = [['57° per step', '6 steps'], ['5.7° per step', '63 steps'], ['0.57° per step', '628 steps'], ['0.057° per step', '6,283 steps']];
		return (
			<>
				<T x={44} y={166} b size={18}>{`gap ${g}`}</T>
				<T x={44} y={296} b size={14} c={s === 1 || s === 2 ? 'text' : 'muted'}>gap 1</T>
				<T x={44} y={344} b size={14} c={s >= 3 ? 'text' : 'muted'}>gap 44</T>
				{PC.map((c, i) => {
					const x = 204 + i * 224;
					const deg = (g / 10 ** i) * DEG;
					const res = (y: number, r: [string, boolean], on: boolean, late: boolean) => (
						<G o={on}>
							<T x={x} y={y - 8} b c={r[1] ? c : 'muted'} size={15}>{r[0]}</T>
							<G o={!r[1] && late}>
								<T x={x} y={y + 11} c="muted" size={13}>looks like gap 0</T>
							</G>
						</G>
					);
					return (
						<g key={c}>
							<Cells x={x - 60} y={4} rows={1} cols={2} cw={60} ch={30} c={c} t={(_, j) => `q_${2 * i + j + 1}`} />
							<T x={x} y={50} c={c} b size={14}>{sp[i][0]}</T>
							<T x={x} y={68} c="muted" size={12.5}>{`circle: ${sp[i][1]}`}</T>
							<Dial x={x} y={168} r={78} />
							<Hand x={x} y={168} r={78} deg={0} c="grey" w={2} dash o={0.6} />
							<Arc x={x} y={168} r={28} len={deg % 360} c={c} />
							<Hand x={x} y={168} r={78} deg={deg} c={c} w={4} slow />
							{res(296, one[i], s >= 1, s >= 2)}
							{res(344, two[i], s >= 3, s >= 4)}
						</g>
					);
				})}
			</>
		);
	},
};

/* 5 ── why the value is not rotated ─────────────────────────────────────── */
const whyNotValue: Scene = {
	w: 960,
	h: 350,
	dur: 3.6,
	caps: [
		'The value of one word, before any rotation',
		'**Not rotated (RoPE):** the word brings the same arrow at position 2 and at position 100',
		'**Rotated by its position** (10° per step): at position 2 the arrow points at 60°…',
		'…and at position 100 it points at 320°. The same word brings different content.',
		'**The same word twice,** at positions 2 and 20: 18 steps apart is 180°, so the two copies cancel. The sum is 0.',
	],
	draw: (s) => {
		const R = 104;
		const cy = 166;
		const X = [160, 480, 800];
		const lab = (x: number, deg: number, c: Hue, t: string) => {
			const [a, b] = at(x, cy, R + 24, deg);
			return <T x={a} y={b} c={c} b size={13.5}>{t}</T>;
		};
		return (
			<>
				{['1. value not rotated (RoPE)', '2. value rotated by its position', '3. rotated, the same word twice'].map((t, i) => (
					<G key={t} o={s >= [0, 2, 4][i]}>
						<T x={X[i]} y={14} b size={14}>{t}</T>
						<Dial x={X[i]} y={cy} r={R} />
					</G>
				))}
				<Hand x={X[0]} y={cy} r={R} deg={40} c="green" w={4.4} />
				<G o={s >= 1}>
					{lab(X[0] + 6, 40, 'green', 'at 2 and\nat 100')}
					<T x={X[0]} y={318} c="green" b size={14}>{'the word brings the same\ncontent everywhere'}</T>
				</G>
				<G o={s >= 2}>
					<Hand x={X[1]} y={cy} r={R} deg={s >= 2 ? 60 : 40} c="blue" w={4.4} />
					{lab(X[1], 60, 'blue', 'at 2')}
				</G>
				<G o={s >= 3}>
					<Hand x={X[1]} y={cy} r={R} deg={s >= 3 ? 1040 : 40} c="orange" w={4.4} slow />
					{lab(X[1] + 8, 320, 'orange', 'at 100')}
					<T x={X[1]} y={318} c="red" b size={14}>{'the same word brings\ndifferent content'}</T>
				</G>
				<G o={s >= 4}>
					<Hand x={X[2]} y={cy} r={R} deg={60} c="blue" w={4.4} />
					<Hand x={X[2]} y={cy} r={R} deg={s >= 4 ? 240 : 40} c="orange" w={4.4} />
					<circle cx={X[2]} cy={cy} r={8} fill={hue('red')} />
					{lab(X[2], 60, 'blue', 'at 2')}
					{lab(X[2], 240, 'orange', 'at 20')}
					<T x={X[2] + 50} y={cy + 20} c="red" b size={14}>sum = 0</T>
					<T x={X[2]} y={318} c="red" b size={14}>{'18 steps apart = 180°:\nthe two copies cancel'}</T>
				</G>
			</>
		);
	},
};

/* 6 ── the KV cache ─────────────────────────────────────────────────────── */
const ropeCache: Scene = {
	w: 960,
	h: 290,
	dur: 4,
	caps: [
		'Tokens 1 to 3 are in the cache. Each key was rotated once, by its own position, and saved.',
		'Generating at position 4: $k_4R_4$ is added, and the query $q_4R_4$ meets the saved keys at gaps 3, 2, 1, 0',
		'Generating at position 5: the first four keys stay exactly as they are. Only $k_5R_5$ is added.',
		'The new query $q_5R_5$ brings the new rotation. Every gap grew by one, but no saved key was touched.',
	],
	draw: (s) => {
		const now = s >= 2 ? 5 : 4;
		const KX = (j: number) => 60 + j * 118;
		const showQ = s === 1 || s === 3;
		return (
			<>
				<T x={12} y={18} a="start" b size={16}>{s === 0 ? 'saved so far' : `generating at position ${now}`}</T>
				<T x={12} y={210} a="start" c="muted" size={14}>KV cache</T>
				<G o={showQ}>
					<T x={878} y={48} c="blue" size={13}>query, used once</T>
					<Box x={878} y={84} w={120} h={48} c="blue" math size={19} hot={showQ}>{`q_${now}R_${now}`}</Box>
				</G>
				<Line p={[KX(1), 84, 818, 84]} c="red" w={2} o={showQ} />
				{[1, 2, 3, 4, 5].map((j) => (
					<g key={j}>
						<G o={j < 4 || (j === 4 ? s >= 1 : s >= 2)} y={j === now && s && !(j < 4 || (j === 4 ? s >= 1 : s >= 2)) ? -20 : 0}>
							<Box x={KX(j)} y={210} w={98} h={48} c={s > 0 && j === now ? 'green' : 'grey'} math size={19} hot={s > 0 && j === now}>{`k_${j}R_${j}`}</Box>
							<T x={KX(j)} y={s > 0 && j === now ? 261 : 252} c={s > 0 && j === now ? 'green' : 'muted'} b={s > 0 && j === now} size={13}>{s > 0 && j === now ? `token ${j}\n(added now)` : `token ${j}`}</T>
						</G>
						<Arr p={[KX(j), 84, KX(j), 184]} c="red" on={showQ && j <= now} d={0.2} flow={showQ && j <= now} />
						<G o={showQ && j <= now} d={0.3}>
							<Box x={KX(j)} y={132} w={62} h={24} c="red" fill="var(--fn-surface)" b size={14}>{`gap ${Math.max(0, now - j)}`}</Box>
						</G>
					</g>
				))}
			</>
		);
	},
};

/* 7 ── past the training length ─────────────────────────────────────────── */
const pastTraining: Scene = {
	w: 960,
	h: 460,
	dur: 4,
	caps: [
		'A model trained on 4,096 tokens. **A fast pair** repeats its wave many times during training, so it knows every value.',
		'On a longer text it only repeats the same wave: nothing new',
		'**The slowest pair** falls slowly from 1 to 0.89 during training. The shaded band is all it ever showed.',
		'On a longer text it keeps falling, to 0.58 at 8,192: values it never had in training',
	],
	draw: (s) => {
		const X = (g: number) => 80 + (g / 8192) * 860;
		const Y1 = (v: number) => 116 - v * 56;
		const Y2 = (v: number) => 246 + (1 - v) * 370;
		const slow = (g: number): [number, number] => [X(g), Y2(Math.cos(g / 10000 ** (126 / 128)))];
		const fast = (g: number): [number, number] => [X(g), Y1(Math.cos(g / 100))];
		return (
			<>
				<T x={80} y={12} a="start" b>A fast pair: the same wave again</T>
				{[1, 0, -1].map((v) => (
					<T key={v} x={70} y={Y1(v)} a="end" c="muted" size={12.5}>{String(v).replace('-', '−')}</T>
				))}
				<Line p={[80, Y1(0), 940, Y1(0)]} o={0.4} />
				<Curve pts={sample(0, 4096, 240, fast)} c="green" w={3.2} slow />
				<Curve pts={sample(4096, 8192, 240, fast)} c="grey" w={3.2} on={s >= 1} slow />
				<G o={s >= 1}>
					<T x={X(6300)} y={34} c="muted" b size={14}>nothing new: it only repeats</T>
				</G>
				<T x={80} y={216} a="start" b>The slowest pair: values it never had in training</T>
				{[1, 0.8, 0.6].map((v) => (
					<T key={v} x={70} y={Y2(v)} a="end" c="muted" size={12.5}>{v.toFixed(1)}</T>
				))}
				<Line p={[80, 236, 80, 416]} />
				<Line p={[80, 416, 940, 416]} />
				<G o={s >= 2}>
					<rect x={80} y={Y2(1)} width={860} height={Math.round(Y2(0.89) - Y2(1))} fill={hue('green')} fillOpacity={0.14} />
					<T x={96} y={306} a="start" c="green" b size={13.5}>shaded: all values seen in training</T>
				</G>
				<Curve pts={sample(0, 4096, 60, slow)} c="green" w={3.6} on={s >= 2} slow />
				<Curve pts={sample(4096, 8192, 60, slow)} c="red" w={3.6} on={s >= 3} slow />
				<G o={s >= 3}>
					<T x={X(5400)} y={366} c="red" b size={14}>{'new: training never\nreached these values'}</T>
				</G>
				<Line p={[X(4096), 24, X(4096), 416]} c="text" dash />
				<T x={X(4096) - 8} y={34} a="end" size={13}>training ends here</T>
				{[0, 2048, 4096, 6144, 8192].map((g) => (
					<T key={g} x={X(g) - (g === 8192 ? 12 : 0)} y={430} c="muted" size={12.5}>{g.toLocaleString('en-US')}</T>
				))}
				<T x={510} y={450} c="muted" size={13}>gap between the two tokens</T>
				<T x={24} y={116} rot={-90} c="muted" size={12.5}>{'cos, its part\nof the score'}</T>
				<T x={24} y={326} rot={-90} c="muted" size={12.5}>{'cos, its part\nof the score'}</T>
			</>
		);
	},
};

const scenes = { onlyTheGap, scoreOpened, blockDiagonal, pairsAndSpeeds, whyNotValue, ropeCache, pastTraining };

export default function Lesson7({ scene, ...rest }: FigureProps & { scene: keyof typeof scenes }) {
	return <FigurePlayer scene={scenes[scene]} {...rest} />;
}
