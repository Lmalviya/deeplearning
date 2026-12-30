/** Animations for the relative position and ALiBi page. Labels and numbers come from the note's own figures. */
import FigurePlayer, { type FigureProps } from './FigurePlayer';
import { Arr, Bar, Cells, G, Num, T, type Hue, type Scene } from './kit';
import { Arc, Curve, DEG, Frame, Line, rd } from './plots';

const SENT = ['a', 'new', 'store', 'opened', 'beside', 'the', 'new', 'mall'];
const mn = (n: number) => String(n).replace('-', '−');

/* 1 ── adding a position moves the arrow ────────────────────────────────── */
const add = (w: [number, number], t: number): [number, number] => [w[0] + Math.sin(t), w[1] + Math.cos(t)];
const NEW: [number, number] = [1, 2];
const STORE: [number, number] = [2, 1];
const addingMoves: Scene = {
	w: 1020,
	h: 400,
	dur: 3.6,
	caps: [
		'The word *new* is the arrow $[1, 2]$',
		'Walk on along $p_2 = [0.91, -0.42]$: 0.91 right and 0.42 down',
		'The result is $[1.91, 1.58]$: a different direction (63° → 40°) and a different length (2.24 → 2.48)',
		'*new store* at positions 2 and 3: both words move. Lengths 2.48 and 2.14, angle 39°, score 4.10',
		'The same words at positions 100 and 101 move somewhere else: lengths 2.90 and 3.10, angle 43°, score 6.63',
	],
	draw: (s) => {
		const plot = (x0: number) => {
			const X = (v: number) => rd(x0 + 30 + v * 88);
			const Y = (v: number) => rd(302 - v * 88);
			const ar = (a: [number, number], b: [number, number]) => [X(a[0]), Y(a[1]), X(b[0]), Y(b[1])] as [number, number, number, number];
			const grid = (
				<>
					{[0, 1, 2, 3].map((v) => (
						<g key={v}>
							<Line p={[X(v), Y(3.1), X(v), Y(-0.15)]} o={v ? 0.25 : 0.9} />
							<Line p={[X(-0.15), Y(v), X(3.2), Y(v)]} o={v ? 0.25 : 0.9} />
							<T x={X(v)} y={Y(0) + 24} c="muted" size={12}>{String(v)}</T>
							{v > 0 && <T x={X(0) - 14} y={Y(v)} c="muted" size={12}>{String(v)}</T>}
						</g>
					))}
				</>
			);
			return { X, Y, ar, grid };
		};
		const O: [number, number] = [0, 0];
		const a = plot(0);
		const e = add(NEW, 2);
		const pair = (x0: number, t: number, on: boolean, ang: string, sum: string, score: string) => {
			const p = plot(x0);
			const n = add(NEW, t);
			const k = add(STORE, t + 1);
			const an = Math.atan2(n[1], n[0]) * DEG;
			const ak = Math.atan2(k[1], k[0]) * DEG;
			const mid = (an + ak) / 2;
			return (
				<G o={on}>
					{p.grid}
					<Arr p={p.ar(O, NEW)} o={0.55} on={on} />
					<Arr p={p.ar(O, STORE)} o={0.55} on={on} />
					<Arr p={p.ar(NEW, n)} c="orange" w={2.4} on={on} d={0.5} />
					<Arr p={p.ar(STORE, k)} c="orange" w={2.4} on={on} d={0.5} />
					<Arr p={p.ar(O, n)} c="blue" w={3.6} on={on} d={1} />
					<Arr p={p.ar(O, k)} c="violet" w={3.6} on={on} d={1} />
					<Arc x={p.X(0)} y={p.Y(0)} r={62} from={ak} len={on ? an - ak : 0} c="red" />
					<T x={rd(p.X(0) + 84 * Math.cos(mid / DEG))} y={rd(p.Y(0) - 84 * Math.sin(mid / DEG))} c="red" b size={14}>{ang}</T>
					<T x={p.X(n[0]) + (t > 9 ? 44 : 8)} y={p.Y(n[1]) - (t > 9 ? 8 : 14)} a={t > 9 ? 'middle' : 'start'} c="blue" size={13}>{`new + p_{${t}}`}</T>
					<T x={p.X(k[0]) + (t > 9 ? 2 : 10)} y={p.Y(k[1]) - 16} a={t > 9 ? 'middle' : 'start'} c="violet" size={13}>{`store + p_{${t + 1}}`}</T>
					<T x={x0 + 160} y={352} size={13.5}>{sum}</T>
					<T x={x0 + 160} y={380} c="red" b size={18}>{`score = ${score}`}</T>
				</G>
			);
		};
		return (
			<>
				<Num x={14} y={14} n="1" c="orange" hot={s < 3} />
				<T x={30} y={14} a="start" b size={14}>adding = walk one arrow, then the other</T>
				{a.grid}
				<Arr p={a.ar(O, NEW)} w={3} />
				<T x={a.X(0.38)} y={a.Y(1.32)} c="muted" size={13}>{'word\nnew'}</T>
				<Arr p={a.ar(NEW, e)} c="orange" w={3} on={s >= 1} flow={s === 1} />
				<G o={s >= 1}>
					<Line p={[a.X(1), a.Y(2), a.X(e[0]), a.Y(2)]} c="orange" dash />
					<Line p={[a.X(e[0]), a.Y(2), a.X(e[0]), a.Y(e[1])]} c="orange" dash />
					<T x={a.X(1.46)} y={a.Y(2) - 12} c="orange" size={12.5}>0.91 right</T>
					<T x={a.X(e[0]) + 8} y={a.Y(1.8)} a="start" c="orange" size={12.5}>0.42 down</T>
					<T x={a.X(1.36)} y={a.Y(1.6)} c="orange" math>p_2</T>
				</G>
				<Arr p={a.ar(O, e)} c="blue" w={3.8} on={s >= 2} />
				<G o={s >= 2}>
					<T x={a.X(1.3)} y={a.Y(0.72)} a="start" c="blue" size={13}>{'new + p_2\n(what attention gets)'}</T>
					<T x={160} y={352} b size={13.5}>[1, 2] + [0.91, −0.42] = [1.91, 1.58]</T>
					<T x={160} y={380} c="blue" size={13}>length 2.24 → 2.48   direction 63° → 40°</T>
				</G>
				<G o={s >= 3}>
					<Num x={360} y={14} n="2" c="orange" hot={s === 3} />
					<T x={376} y={14} a="start" b size={14}>new store at positions 2 and 3</T>
				</G>
				{pair(346, 2, s >= 3, '39°', 'lengths 2.48 and 2.14, angle 39°', '4.10')}
				<G o={s >= 4}>
					<Num x={704} y={14} n="3" c="orange" hot={s === 4} />
					<T x={720} y={14} a="start" b size={14}>new store at positions 100 and 101</T>
				</G>
				{pair(692, 100, s >= 4, '43°', 'lengths 2.90 and 3.10, angle 43°', '6.63')}
			</>
		);
	},
};

/* 2 ── the matrix of gaps ───────────────────────────────────────────────── */
const gapMatrix: Scene = {
	w: 980,
	h: 470,
	dur: 4,
	caps: [
		'Each cell holds the gap $r = j - i$, from the query (row) to the key (column)',
		'Read along the *store* row: a different gap for every token',
		'*store → new* and *mall → new* are both $r = -1$: same diagonal, same gap, so the same position information is used wherever the pair sits',
		'*store → opened* is $r = +1$. The sign keeps the direction: −1 is one step before, +1 one step after.',
		'A decoder (causal mask) uses only the blue half and the 0 diagonal',
		'An 8 × 8 matrix has 64 cells but needs only 15 different gaps, −7 to +7',
	],
	draw: (s) => {
		const X = 150;
		const Y = 92;
		const c = 42;
		const on = (i: number, j: number) => (s === 1 ? i === 2 : s === 2 ? j - i === -1 : s === 3 ? Math.abs(j - i) === 1 && i === 2 : s === 4 ? j <= i : true);
		return (
			<>
				<T x={X + 168} y={14} c="muted" size={13}>key j  (the token being looked at)</T>
				<T x={34} y={Y + 168} c="muted" size={13}>{'query i\n(the token\nlooking)'}</T>
				{SENT.map((w, i) => (
					<g key={i}>
						<T x={X + (i + 0.5) * c - 4} y={Y - 10} a="start" rot={-48} size={13}>{`${i + 1} ${w}`}</T>
						<T x={X - 8} y={Y + (i + 0.5) * c} a="end" size={13} b={i === 2 && s >= 1 && s <= 3}>{`${w} ${i + 1}`}</T>
					</g>
				))}
				<Cells x={X} y={Y} rows={8} cols={8} cw={c} cc={(i, j) => (j < i ? 'blue' : j > i ? 'orange' : 'grey')} v={(i, j) => (i === j ? 5 : 12 + Math.abs(j - i) * 7)} t={(i, j) => (j > i ? `+${j - i}` : mn(j - i))} o={(i, j) => (on(i, j) ? 1 : 0.18)} />
				<Frame x={X + c} y={Y + 2 * c} w={c} h={c} o={s === 2 || s === 5} />
				<Frame x={X + 6 * c} y={Y + 7 * c} w={c} h={c} o={s === 2 || s === 5} />
				<Frame x={X + 3 * c} y={Y + 2 * c} w={c} h={c} c="violet" o={s === 3 || s === 5} />
				<T x={X + 168} y={Y + 354} b size={14}>each cell: the gap  r = j − i</T>
				<T x={530} y={62} a="start" b size={16}>Put the gap into the score, not into the word</T>
				<T x={530} y={92} a="start" size={14} math>{'score_{ij} = q_i · k_j / √d  +  a term that sees position only through r = j − i'}</T>
				<G o={s >= 2}>
					<Frame x={532} y={140} w={20} h={20} />
					<T x={564} y={150} a="start" c="red" b size={13.5}>store → new (3 → 2) and mall → new (8 → 7): both r = −1</T>
					<T x={564} y={182} a="start" c="muted" size={13}>{'Same diagonal, same gap: the same position information\nis used, wherever the pair sits.'}</T>
				</G>
				<G o={s >= 3}>
					<Frame x={532} y={220} w={20} h={20} c="violet" />
					<T x={564} y={230} a="start" c="violet" b size={13.5}>store → opened (3 → 4): r = +1</T>
					<T x={564} y={254} a="start" c="muted" size={13}>The sign keeps the direction: −1 before, +1 after.</T>
				</G>
				<G o={s >= 4}>
					<T x={564} y={300} a="start" b size={13.5}>Blue cells: key before the query. Orange: key after.</T>
					<T x={564} y={324} a="start" c="muted" size={13}>A decoder (causal mask) uses only the blue half and the 0 diagonal.</T>
				</G>
				<G o={s >= 5}>
					<T x={532} y={380} a="start" c="violet" b size={14}>{'An 8 × 8 score matrix needs only 15 different gaps (−7 … +7).\nEach method decides what goes into one diagonal.'}</T>
				</G>
			</>
		);
	},
};

/* 3 ── ALiBi ────────────────────────────────────────────────────────────── */
const soft8 = (m: number) => {
	const e = SENT.map((_, j) => Math.exp(-m * (7 - j)));
	const z = e.reduce((a, b) => a + b, 0);
	return e.map((v) => v / z);
};
const alibi: Scene = {
	w: 1060,
	h: 446,
	dur: 4,
	caps: [
		'A fixed ramp is added to the scores: bias = −m × distance, nothing learned. Here $m = 1/2$; the empty cells are masked, because a decoder looks back only.',
		'8 heads, 8 slopes. The steepest head, $m = 1/2$, reaches −32 at distance 64',
		'Each next slope is half as steep, down to $m = 1/256$, which stays near 0',
		'Attention of *mall* when all content scores are 0. With $m = 1/2$ the head looks close.',
		'With $m = 1/256$ it looks everywhere',
	],
	draw: (s) => {
		const X = 78;
		const Y = 96;
		const c = 34;
		const PX = (d: number) => 448 + d * 3.1;
		const PY = (v: number) => 74 - v * 8.4;
		const lines: [number, Hue, string][] = [[2, 'red', 'm = 1/2'], [4, 'orange', 'm = 1/4'], [8, 'violet', 'm = 1/8'], [16, 'blue', 'm = 1/16'], [32, 'green', ''], [64, 'green', '1/32 … 1/256'], [128, 'green', ''], [256, 'green', '']];
		return (
			<>
				<Num x={14} y={14} n="1" c="orange" hot={s === 0} />
				<T x={30} y={14} a="start" b size={14}>a fixed ramp added to the scores (m = 1/2)</T>
				{SENT.map((w, i) => (
					<g key={i}>
						<T x={X + (i + 0.5) * c - 4} y={Y - 8} a="start" rot={-48} size={12}>{`${i + 1} ${w}`}</T>
						<T x={X - 6} y={Y + (i + 0.5) * c} a="end" size={12}>{`${w} ${i + 1}`}</T>
					</g>
				))}
				<Cells x={X} y={Y} rows={8} cols={8} cw={c} size={11} cc={(i, j) => (j < i ? 'blue' : 'grey')} v={(i, j) => (j < i ? 10 + (i - j) * 7 : j === i ? 4 : 1)} t={(i, j) => (j > i ? '' : mn((j - i) / 2))} o={(i, j) => (j > i ? 0.35 : 1)} d={(i, j) => Math.max(0, i - j) * 0.08} />
				<T x={X + 136} y={Y + 304} c="muted" size={12.5}>{'bias = −m × distance; nothing learned.\nEmpty: masked (a decoder looks back only).'}</T>
				<G o={s >= 1}>
					<Num x={404} y={14} n="2" c="orange" hot={s === 1 || s === 2} />
					<T x={420} y={14} a="start" b size={14}>8 heads, 8 slopes: 1/2, 1/4, …, 1/256</T>
					<Line p={[PX(0), PY(0), PX(0), PY(-34)]} />
					<Line p={[PX(0), PY(-34), PX(80), PY(-34)]} />
					{[0, -10, -20, -30].map((v) => (
						<T key={v} x={PX(0) - 8} y={PY(v)} a="end" c="muted" size={12}>{mn(v)}</T>
					))}
					{[0, 20, 40, 60].map((v) => (
						<T key={v} x={PX(v)} y={PY(-34) + 14} c="muted" size={12}>{String(v)}</T>
					))}
					<T x={PX(36)} y={PY(-34) + 32} c="muted" size={12.5}>distance back</T>
					<T x={408} y={PY(-17)} rot={-90} c="muted" size={12.5}>bias added to the score</T>
				</G>
				{lines.map(([m, k, t], i) => (
					<g key={m}>
						<Curve pts={[[PX(0), PY(0)], [PX(64), PY(-64 / m)]]} c={k} w={i < 4 ? 3 : 2} on={i ? s >= 2 : s >= 1} d={i * 0.15} />
						{t && (
							<G o={i ? s >= 2 : s >= 1} d={0.5}>
								<T x={PX(64) + 6} y={PY(-64 / m)} a="start" c={k} size={12.5}>{t}</T>
							</G>
						)}
					</g>
				))}
				<G o={s >= 2}>
					<T x={404} y={422} a="start" c="muted" size={12}>{"below 1% of the nearest token's weight after\n9 tokens (m = 1/2), after 1,179 tokens (m = 1/256)"}</T>
				</G>
				<G o={s >= 3}>
					<Num x={754} y={14} n="3" c="orange" hot={s >= 3} />
					<T x={770} y={14} a="start" b size={14}>{"attention of 'mall' (content scores all 0)"}</T>
				</G>
				{([[2, 'red', 'm = 1/2: looks close', 200, 3], [256, 'blue', 'm = 1/256: looks everywhere', 350, 4]] as [number, Hue, string, number, number][]).map(([m, k, t, y, st]) => (
					<G key={m} o={s >= st}>
						<T x={760} y={y - (m === 2 ? 140 : 74)} a="start" c={k} b size={13.5}>{t}</T>
						<Line p={[756, y, 1050, y]} />
						{soft8(1 / m).map((v, j) => (
							<g key={j}>
								<Bar x={760 + j * 36} y={y} w={28} h={rd(v * 260)} up c={k} on={s >= st} d={j * 0.07} />
								<T x={774 + j * 36} y={rd(y - v * 260 - 10)} size={11.5}>{v.toFixed(2)}</T>
								{m === 256 && <T x={782 + j * 36} y={y + 12} a="end" rot={-42} size={12}>{SENT[j]}</T>}
							</g>
						))}
					</G>
				))}
			</>
		);
	},
};

const scenes = { addingMoves, gapMatrix, alibi };

export default function Lesson6({ scene, ...rest }: FigureProps & { scene: keyof typeof scenes }) {
	return <FigurePlayer scene={scenes[scene]} {...rest} />;
}
