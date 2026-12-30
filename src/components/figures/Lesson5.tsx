/** Animations for the position foundations page. Labels and numbers come from the note's own figures. */
import FigurePlayer, { type FigureProps } from './FigurePlayer';
import { Arr, Bar, Box, Cells, G, Num, Panel, T, type Hue, type Scene } from './kit';
import { Arc, Curve, DEG, Dial, Frame, Hand, Line, Row, at, rd, sample } from './plots';

const fx = (n: number, d = 2) => n.toFixed(d).replace('-', '−');

/* 1 ── the two dogs ─────────────────────────────────────────────────────── */
const WORDS = ['the', 'dog', 'chased', 'another', 'dog'];
const XIN = [['.20', '−.50', '.10', '.40'], ['.90', '.30', '−.40', '.20'], ['−.30', '.80', '.50', '−.10'], ['.10', '−.20', '.70', '.60'], ['.90', '.30', '−.40', '.20']];
const XOUT = [['−.07', '.34', '.16', '.05'], ['.43', '.16', '.43', '.58'], ['−.31', '.40', '.01', '−.22'], ['−.41', '.44', '−.04', '−.31'], ['.43', '.16', '.43', '.58']];
const DW = [0.38, 0.25, 0.03, 0.09, 0.25];
const dogRow = (i: number) => i === 1 || i === 4;
const twoDogs: Scene = {
	w: 980,
	h: 350,
	dur: 3.6,
	caps: [
		'**Same input.** Both *dog*s are the same token, so they start as the same vector.',
		'**Same weights.** Each *dog*’s query is compared with the same five keys; where it sits never enters.',
		'**Same output.** Same weights over the same values give the same output for both.',
		'Identical: which dog chased?',
	],
	draw: (s) => (
		<>
			<T x={182} y={24} b size={16}>token vectors</T>
			<T x={182} y={46} c="muted" size={13}>5 × 4, no position</T>
			<T x={182} y={334} c="blue" size={14}>the same vector enters twice</T>
			{WORDS.map((w, i) => (
				<T key={i} x={80} y={90 + i * 46} a="end" b={dogRow(i)} c={dogRow(i) ? 'blue' : 'muted'}>{`${i + 1}  ${w}`}</T>
			))}
			<Cells x={90} y={68} rows={5} cols={4} cw={46} ch={46} gap={4} cc={(i) => (dogRow(i) ? 'blue' : 'grey')} v={(i) => (dogRow(i) ? 34 : 8)} t={(i, j) => XIN[i][j]} />
			<Arr p={[284, 180, 366, 146]} on={s >= 1} flow={s === 1} />
			<G o={s >= 1}>
				<T x={500} y={24} b size={16}>attention weights of each dog</T>
				<T x={500} y={46} c="muted" size={13}>over positions 1 to 5</T>
				{WORDS.map((w, j) => (
					<T key={j} x={400 + j * 50} y={100} c="muted" size={12}>{w}</T>
				))}
				{[0, 1].map((r) => (
					<g key={r}>
						<Cells x={375} y={116 + r * 62} rows={1} cols={5} cw={50} ch={44} v={(_, j) => 8 + DW[j] * 150} t={(_, j) => fx(DW[j])} d={(_, j) => 0.2 + j * 0.1} o={() => (s >= 1 ? 1 : 0)} />
						<T x={500} y={r ? 238 : 172 - 4} c="blue" size={12}>{r ? 'dog (position 5)' : 'dog (position 2)'}</T>
					</g>
				))}
			</G>
			<Arr p={[632, 146, 706, 180]} on={s >= 2} flow={s === 2} />
			<G o={s >= 2}>
				<T x={806} y={24} b size={16}>attention output</T>
				<T x={806} y={46} c="muted" size={13}>5 × 4</T>
				<Cells x={714} y={68} rows={5} cols={4} cw={46} ch={46} gap={4} cc={(i) => (dogRow(i) ? 'blue' : 'grey')} v={(i) => (dogRow(i) ? 34 : 8)} t={(i, j) => XOUT[i][j]} />
			</G>
			<Arr p={[902, 137, 902, 275]} bend={22} c="red" on={s >= 3} />
			<Arr p={[902, 275, 902, 137]} bend={-22} c="red" on={s >= 3} />
			<G o={s >= 3}>
				<T x={806} y={320} c="red" b>identical: which dog chased?</T>
			</G>
		</>
	),
};

/* 2 ── counting ─────────────────────────────────────────────────────────── */
const counting: Scene = {
	w: 1060,
	h: 330,
	dur: 3.6,
	caps: [
		'Add the position number to the word: $p_t = [t, 0, 0, 0]$. At position 1 the two words still point different ways (cos 0.58).',
		'At position 500 the count is 500 while the word lives in numbers below 1.',
		'cos = 1.000: the two words look the same. The word is 0.2% of the length.',
		'Attention compares codes by a dot product. Positions 2 and 3, one step apart: 6',
		'Positions 100 and 101, also one step apart: 10,100',
		'Positions 1,000 and 1,001: 1,001,000. Same distance, three very different scores.',
	],
	draw: (s) => {
		const rows: [string, string, string[], number][] = [
			['dog, position 1', 'a', ['1.9', '0.3', '−0.4', '0.2'], 74],
			['chased, position 1', 'a', ['0.7', '0.8', '0.5', '−0.1'], 112],
			['dog, position 500', 'b', ['500.9', '0.3', '−0.4', '0.2'], 186],
			['chased, position 500', 'b', ['499.7', '0.8', '0.5', '−0.1'], 224],
		];
		const dots: [number, number, string][] = [[2, 3, '6'], [100, 101, '10,100'], [1000, 1001, '1,001,000']];
		return (
			<>
				<Num x={18} y={18} n="1" c="orange" hot={s < 3} />
				<T x={36} y={18} a="start" b>{'add the position number to the word'}</T>
				<T x={178} y={56} c="orange" size={12}>position</T>
				<T x={278} y={56} c="blue" size={12}>word</T>
				{rows.map(([n, k, v, y]) => (
					<G key={n} o={k === 'a' || s >= 1}>
						<T x={146} y={y + 16} a="end" size={14}>{n}</T>
						<Row x={153} y={y} cw={50} vals={v} cs={['orange', 'blue', 'blue', 'blue']} />
					</G>
				))}
				<Line p={[364, 74, 364, 144]} c="green" w={2.4} />
				<T x={374} y={109} a="start" c="green" size={13.5}>{'cos = 0.58\nstill two\ndifferent words'}</T>
				<Line p={[364, 186, 364, 256]} c="red" w={2.4} o={s >= 2} />
				<G o={s >= 2}>
					<T x={374} y={221} a="start" c="red" size={13.5}>{'cos = 1.000\nthe two words\nlook the same'}</T>
					<T x={250} y={286} c="red" size={14}>the word is 0.2% of the length</T>
				</G>
				<G o={s >= 3}>
					<Num x={528} y={18} n="2" c="orange" hot={s >= 3} />
					<T x={546} y={18} a="start" b>attention compares codes by a dot product</T>
					<T x={740} y={50} c="muted" size={13}>two tokens one step apart</T>
				</G>
				{dots.map(([a, b, v], i) => {
					const y = 74 + i * 62;
					return (
						<G key={a} o={s >= 3 + i}>
							<T x={566} y={y + 16} a="end" size={14} math>{`p_{${a}}`}</T>
							<Row x={572} y={y} cw={38} size={12} vals={[String(a), '0', '0', '0']} cs="orange" strong={(j) => j === 0} />
							<T x={736} y={y + 15} size={20} b>·</T>
							<T x={788} y={y + 16} a="end" size={14} math>{`p_{${b}}`}</T>
							<Row x={794} y={y} cw={38} size={12} vals={[String(b), '0', '0', '0']} cs="orange" strong={(j) => j === 0} />
							<T x={956} y={y + 16} a="start" b size={16} c={s >= 5 ? 'red' : 'text'}>{`= ${v}`}</T>
						</G>
					);
				})}
				<G o={s >= 5}>
					<T x={760} y={286} c="red">{'Same distance, three very different scores:\na head cannot learn one rule for "one step left".'}</T>
				</G>
			</>
		);
	},
};

/* 3 ── dividing by the length ───────────────────────────────────────────── */
const divideLength: Scene = {
	w: 960,
	h: 350,
	dur: 3.6,
	caps: [
		'Divide by the length: $p_t = [t/N, 0, 0, 0]$. While generating, after 5 tokens, $N = 5$',
		'The second *dog* is at position 5: its code is $5/5 = 1.00$, and it enters as $[1.90, 0.3, -0.4, 0.2]$',
		'Later in the same generation, after 50 tokens: $N = 50$. The *dog* is still at position 5',
		'Its code is now $5/50 = 0.10$, and it enters as $[1.00, 0.3, -0.4, 0.2]$',
		'Same token, same position 5, two different vectors. Only $N$ changed: the key stored for this dog is now wrong.',
	],
	draw: (s) => {
		const block = (y: number, n: number, code: string, out: string, a: boolean, b: boolean) => (
			<>
				<G o={a}>
					<Num x={18} y={y} n={n === 5 ? '1' : '2'} c="orange" hot={(n === 5) === s < 2} />
					<T x={36} y={y} a="start">{n === 5 ? 'while generating, after 5 tokens:  N = 5' : 'later in the same generation, after 50 tokens:  N = 50'}</T>
					{WORDS.map((w, i) => (
						<g key={i}>
							<T x={72 + i * 84} y={y + 26} c="muted" size={12}>{String(i + 1)}</T>
							<Box x={72 + i * 84} y={y + 48} w={80} h={28} c={i === 4 ? 'blue' : 'grey'} size={14} b={i === 4} hot={i === 4 && b}>{w}</Box>
						</g>
					))}
					{n === 50 && <T x={460} y={y + 48} a="start" c="muted">…  45 more tokens</T>}
				</G>
				<G o={b}>
					<T x={120} y={y + 80} c="blue" size={13}>token: dog</T>
					<Row x={30} y={y + 90} cw={46} vals={['0.9', '0.3', '−0.4', '0.2']} cs="blue" />
					<T x={234} y={y + 106} size={20}>+</T>
					<T x={346} y={y + 80} c="orange" size={13}>{`position code: 5 / ${n} = ${code}`}</T>
					<Row x={254} y={y + 90} cw={46} vals={[code, '0', '0', '0']} cs="orange" strong={(j) => j === 0} />
					<T x={458} y={y + 106} size={20}>=</T>
					<T x={570} y={y + 80} c="violet" size={13}>what attention sees</T>
					<Row x={478} y={y + 90} cw={46} vals={[out, '0.3', '−0.4', '0.2']} cs="violet" />
				</G>
			</>
		);
		return (
			<>
				{block(20, 5, '1.00', '1.90', true, s >= 1)}
				{block(204, 50, '0.10', '1.00', s >= 2, s >= 3)}
				<Line p={[676, 126, 690, 126]} c="red" w={2.6} o={s >= 4} />
				<Line p={[690, 126, 690, 310]} c="red" w={2.6} o={s >= 4} />
				<Line p={[676, 310, 690, 310]} c="red" w={2.6} o={s >= 4} />
				<G o={s >= 4}>
					<T x={704} y={218} a="start" c="red">{'same token, same position 5,\ntwo different vectors\n\nonly N changed: the key stored\nfor this dog is now wrong'}</T>
				</G>
			</>
		);
	},
};

/* 4 ── binary ───────────────────────────────────────────────────────────── */
const bit = (p: number, r: number) => (p >> (3 - r)) & 1;
const binary: Scene = {
	w: 980,
	h: 430,
	dur: 3.8,
	caps: [
		'One binary digit per number: $5 = 0101$, so the code is $[0, 1, 0, 1]$',
		'The *dog* enters as $[0.9, 1.3, -0.4, 1.2]$. Every entry of the code is 0 or 1, so the word is never drowned; and 5 is 0101 in any sequence.',
		'The codes of positions 0 to 15, one column per position',
		'Read across, each row is a wave with its own speed, like the hands of a clock, but each wave jumps.',
		'7 → 8: all four numbers jump',
		'8 → 9: only one number changes',
		"15 differs from 7 in one number, the same as 7's neighbour 6: a far position can look close, a neighbour far.",
	],
	draw: (s) => {
		const X = 160;
		const Y = 178;
		const cw = 42;
		const rh = 42;
		return (
			<>
				<Num x={18} y={18} n="1" c="orange" hot={s < 2} />
				<T x={36} y={18} a="start" b>one binary digit per number, added to the token:  5 = 0101</T>
				<T x={122} y={48} c="blue" size={13}>token: dog</T>
				<Row x={30} y={58} cw={46} vals={['0.9', '0.3', '−0.4', '0.2']} cs="blue" />
				<T x={234} y={74} size={20}>+</T>
				<T x={346} y={48} c="orange" size={13}>position code for 5</T>
				<Row x={254} y={58} cw={46} vals={['0', '1', '0', '1']} cs="orange" strong={(j) => j % 2 === 1} />
				<G o={s >= 1}>
					<T x={458} y={74} size={20}>=</T>
					<T x={570} y={48} c="violet" size={13}>what attention sees</T>
					<Row x={478} y={58} cw={46} vals={['0.9', '1.3', '−0.4', '1.2']} cs="violet" />
					<T x={676} y={74} a="start" c="green" size={13}>{'every entry is 0 or 1: the word is never\ndrowned; 5 is 0101 in any sequence'}</T>
				</G>
				<G o={s >= 2}>
					<Num x={18} y={122} n="2" c="orange" hot={s >= 2} />
					<T x={36} y={122} a="start" b>the codes of positions 0 to 15, one column per position</T>
					<T x={X - 12} y={Y - 12} a="end" c="muted" size={13}>position</T>
					{Array.from({ length: 16 }, (_, p) => (
						<T key={p} x={X + (p + 0.5) * cw} y={Y - 12} size={13} b={(s === 4 && (p === 7 || p === 8)) || (s === 5 && (p === 8 || p === 9)) || (s === 6 && (p === 7 || p === 15 || p === 6))} c={s === 6 && (p === 7 || p === 15 || p === 6) ? 'red' : 'muted'}>{String(p)}</T>
					))}
					{[8, 4, 2, 1].map((v, r) => (
						<g key={v}>
							<T x={X - 12} y={Y + (r + 0.5) * rh} a="end" size={13}>{`number ${r + 1} (${v}s)`}</T>
							<Cells x={X} y={Y + r * rh} rows={1} cols={16} cw={cw} ch={rh} gap={6} v={(_, p) => (bit(p, r) ? 38 : 6)} t={(_, p) => String(bit(p, r))} o={(_, p) => (s === 6 && ![6, 7, 15].includes(p) ? 0.3 : 1)} />
						</g>
					))}
				</G>
				{[8, 4, 2, 1].map((v, r) => {
					const pts: [number, number][] = [];
					for (let p = 0; p < 16; p++) {
						const y = Y + r * rh + (bit(p, r) ? 3 : rh - 3);
						pts.push([X + p * cw, y], [X + (p + 1) * cw, y]);
					}
					return (
						<g key={v}>
							<Curve pts={pts} c="violet" w={3} on={s >= 3} d={r * 0.2} slow />
							<G o={s >= 3}>
								<T x={X + 16 * cw + 10} y={Y + (r + 0.5) * rh} a="start" c="violet" size={13}>{`repeats every ${v * 2}`}</T>
							</G>
						</g>
					);
				})}
				<Frame x={X + 7 * cw - 1} y={Y - 2} w={2 * cw + 2} h={4 * rh + 4} o={s === 4} />
				<Frame x={X + 8 * cw - 1} y={Y - 2} w={2 * cw + 2} h={4 * rh + 4} c="green" dash o={s === 5} />
				<G o={s >= 4}>
					<T x={X} y={372} a="start" c="red">7 → 8: all four numbers jump</T>
				</G>
				<G o={s >= 5}>
					<T x={X + 300} y={372} a="start" c="green">8 → 9: one number changes</T>
				</G>
				<G o={s >= 6}>
					<T x={X} y={402} a="start" c="red">{"15 differs from 7 in one number, the same as 7's neighbour 6: a far position can look close, a neighbour far."}</T>
				</G>
			</>
		);
	},
};

/* 5a ── one hand: sin and cos ───────────────────────────────────────────── */
const HANDS = [1 * DEG, 0, 90, 180, 270];
const hand: Scene = {
	w: 940,
	h: 360,
	dur: [4.5, 3, 3, 3, 3],
	caps: [
		'One hand at angle $\\theta = 1$ radian (57°). $\\sin\\theta = 0.841$ is how far right the tip is; $\\cos\\theta = 0.540$ is how far up.',
		'The hand points at 12: $\\sin = 0$, $\\cos = 1$',
		'It points at 3: $\\sin = 1$, $\\cos = 0$',
		'It points at 6: $\\sin = 0$, $\\cos = -1$',
		'It points at 9: $\\sin = -1$, $\\cos = 0$. The pair (sin, cos) is where the hand points; both stay between −1 and 1.',
	],
	draw: (s) => {
		const cx = 170;
		const cy = 180;
		const R = 120;
		const th = HANDS[s];
		const sn = rd(Math.sin(th / DEG) * 1000) / 1000;
		const cs = rd(Math.cos(th / DEG) * 1000) / 1000;
		return (
			<>
				<Dial x={cx} y={cy} r={R} />
				{[['12', 0, -1], ['3', 1, 0], ['6', 0, 1], ['9', -1, 0]].map(([n, a, b]) => (
					<T key={n as string} x={cx + (a as number) * (R + 20)} y={cy + (b as number) * (R + 18)} c="muted" size={13}>{n as string}</T>
				))}
				<rect className="fk-rot" x={cx} y={cy - 2.5} width={R} height={5} fill="var(--fig-orange)" style={{ transformOrigin: `${cx}px ${cy}px`, transform: `scaleX(${sn})` }} />
				<g className="fk-rot" style={{ transform: `translateX(${rd(sn * R)}px)` }}>
					<rect className="fk-rot" x={cx - 2.5} y={cy - R} width={5} height={R} fill="var(--fig-blue)" style={{ transformOrigin: `${cx}px ${cy}px`, transform: `scaleY(${cs})` }} />
				</g>
				<Arc x={cx} y={cy} r={34} from={90 - th} len={th} c="violet" w={2.4} />
				<Hand x={cx} y={cy} r={R} deg={90 - th} c="violet" w={4} dot />
				<T x={336} y={150} a="start" c="orange" b>{`sin θ = ${fx(sn, 3)}`}</T>
				<T x={336} y={170} a="start" c="orange" size={13}>how far right</T>
				<T x={336} y={204} a="start" c="blue" b>{`cos θ = ${fx(cs, 3)}`}</T>
				<T x={336} y={224} a="start" c="blue" size={13}>how far up</T>
				<T x={700} y={40} c="muted" size={14}>(sin, cos) = where the hand points; both stay between −1 and 1</T>
				{[['12', 0, '0', '1'], ['3', 90, '1', '0'], ['6', 180, '0', '−1'], ['9', 270, '−1', '0']].map(([n, d, a, b], i) => (
					<G key={n as string} o={s > i ? 1 : 0.18}>
						<Dial x={520 + i * 118} y={138} r={44}>
							<Hand x={520 + i * 118} y={138} r={44} deg={90 - (d as number)} c="violet" dot />
						</Dial>
						<T x={520 + i * 118} y={212} size={14}>{`points at ${n}`}</T>
						<T x={520 + i * 118} y={242} c="orange" size={14}>{`sin = ${a}`}</T>
						<T x={520 + i * 118} y={268} c="blue" size={14}>{`cos = ${b}`}</T>
					</G>
				))}
			</>
		);
	},
};

/* 5b ── the turning hand draws a wave ───────────────────────────────────── */
const HUES: Hue[] = ['violet', 'blue', 'green', 'tan', 'pink', 'red', 'grey', 'violet'];
const handToWave: Scene = {
	w: 960,
	h: 330,
	dur: [2.4, 2, 2, 2, 2, 2, 2, 2.4, 4],
	caps: [
		'Turn the hand by 1 radian for every token, and write down how far right the tip is. Position 0: $\\sin 0 = 0.00$',
		'Position 1: the tip is 0.84 to the right',
		'Position 2: the tip is 0.909 to the right',
		'Position 3: 0.14',
		'Position 4: the tip is now left of the centre, −0.76',
		'Position 5: −0.96',
		'Position 6: −0.28',
		'Position 7: 0.66. After $2\\pi \\approx 6.28$ tokens the hand has made a full turn and the values repeat.',
		'Joined up, the values are a wave: $\\sin(t)$. One full turn is its period, 6.28 tokens.',
	],
	draw: (s) => {
		const cx = 150;
		const cy = 165;
		const R = 108;
		const n = Math.min(s, 7);
		const X = (t: number) => 370 + t * 72;
		const Y = (v: number) => 172 - v * 92;
		const tip = at(cx, cy, R, 90 - n * DEG);
		return (
			<>
				<T x={cx} y={14} b>the hand turns 1 radian per token</T>
				<Dial x={cx} y={cy} r={R} />
				{HUES.slice(0, 7).map((c, t) => {
					const [lx, ly] = at(cx, cy, R + 16, 90 - t * DEG);
					return (
						<G key={t} o={n >= t ? 1 : 0}>
							<Hand x={cx} y={cy} r={R} deg={90 - t * DEG} c={c} w={1.6} dot o={0.55} />
							<T x={lx} y={ly} c={c} b size={14}>{String(t)}</T>
						</G>
					);
				})}
				<Line p={[cx, tip[1], tip[0], tip[1]]} c="orange" w={2.6} dash />
				<Hand x={cx} y={cy} r={R} deg={90 - n * DEG} c="orange" w={4.4} dot />
				<T x={cx} y={312} c="orange" size={14}>{`position ${n}: the tip is ${fx(Math.abs(Math.sin(n)), 2)} to the ${Math.sin(n) < 0 ? 'left' : 'right'}`}</T>
				<T x={620} y={14} b>how far right the tip is at each position: that is sin(t), a wave</T>
				<Line p={[X(0), Y(0), X(7.6), Y(0)]} />
				{[1, -1].map((v) => (
					<T key={v} x={X(0) - 14} y={Y(v)} a="end" c="muted" size={13}>{v > 0 ? '+1' : '−1'}</T>
				))}
				<Curve pts={sample(0, 7.5, 120, (t) => [X(t), Y(Math.sin(t))])} c="orange" on={s >= 8} slow />
				{HUES.map((c, t) => (
					<g key={t}>
						<T x={X(t)} y={299} c="muted" size={13}>{String(t)}</T>
						<G o={n >= t} d={0.4}>
							<Line p={[X(t), Y(0), X(t), Y(Math.sin(t))]} c="orange" dash />
							<circle cx={X(t)} cy={rd(Y(Math.sin(t)))} r={6} fill={`var(--fig-${c})`} />
							<T x={X(t) + (t === 0 ? 4 : 0)} y={Y(Math.sin(t)) + (Math.sin(t) >= 0 ? -16 : 17)} size={13}>{fx(Math.sin(t))}</T>
						</G>
					</g>
				))}
				<T x={X(3.6)} y={319} c="muted" size={13}>position t</T>
				<G o={s >= 7}>
					<Arr p={[X(3.14), 44, X(0), 44]} c="violet" on={s >= 7} />
					<Arr p={[X(3.14), 44, X(6.28), 44]} c="violet" on={s >= 7} />
					<T x={X(3.14)} y={34} c="violet" size={13}>one full turn = 6.28 tokens, then the values repeat</T>
				</G>
			</>
		);
	},
};

/* 5c ── the dot product of two hands ────────────────────────────────────── */
const DOTS: [string, number, string][] = [['same direction', 0, 'cos 0 = 1'], ['1 radian apart', DEG, 'cos 1 = 0.540'], ['quarter turn apart', 90, 'cos 90° = 0'], ['opposite', 180, 'cos 180° = −1']];
const dotProduct: Scene = {
	w: 960,
	h: 350,
	dur: 3.4,
	caps: [
		'Two hands in the same direction: $\\cos 0 = 1$',
		'Turn one of them away by 1 radian: $\\cos 1 = 0.540$',
		'A quarter turn apart: $\\cos 90° = 0$',
		'Opposite: $\\cos 180° = -1$',
		'Positions 2 and 3 are 1 radian apart, and their dot product is 0.540',
		'Positions 100 and 101 point somewhere else entirely, but they are also 1 radian apart: 0.540 again. Only the angle between two hands counts.',
	],
	draw: (s) => {
		const k = Math.min(s, 3);
		const cx = 640;
		const cy = 165;
		const R = 92;
		return (
			<>
				<T x={210} y={16} b>the dot product only sees the angle between them</T>
				<Dial x={120} y={155} r={92} />
				<Arc x={120} y={155} r={34} from={73 - DOTS[k][1]} len={DOTS[k][1]} c="violet" />
				<Hand x={120} y={155} r={92} deg={73} c="blue" w={4} dot />
				<Hand x={120} y={155} r={92} deg={73 - DOTS[k][1]} c="orange" w={4} dash dot />
				{DOTS.map(([n, , v], i) => (
					<G key={n} o={s >= i ? 1 : 0.12}>
						<Panel x={238} y={64 + i * 50} w={246} h={42} c={k === i && s < 4 ? 'violet' : 'grey'} hot={s === i} />
						<T x={250} y={85 + i * 50} a="start" size={13.5}>{n}</T>
						<T x={474} y={85 + i * 50} a="end" b size={14}>{v}</T>
					</G>
				))}
				<G o={s >= 4}>
					<T x={740} y={16} b>where they point does not matter</T>
					<Dial x={cx} y={cy} r={R} />
				</G>
				{([[2, 'blue', 4], [3, 'blue', 4], [100, 'orange', 5], [101, 'orange', 5]] as [number, Hue, number][]).map(([p, c, st], i) => {
					const [lx, ly] = at(cx, cy, R + 18, 90 - p * DEG);
					return (
						<G key={p} o={s >= st}>
							<Hand x={cx} y={cy} r={R} deg={s >= st ? 90 - p * DEG : 90} c={c} dash={i % 2 === 1} dot slow />
							<T x={lx} y={ly} c={c} b size={14}>{String(p)}</T>
						</G>
					);
				})}
				<G o={s >= 4}>
					<T x={764} y={122} a="start" c="blue" size={13}>{'positions 2 and 3\n(0.909, −0.416)·(0.141, −0.990)'}</T>
					<T x={764} y={150} a="start" c="blue" b>= 0.540</T>
				</G>
				<G o={s >= 5}>
					<T x={764} y={204} a="start" c="orange" size={13}>{'positions 100 and 101\n(−0.506, 0.862)·(0.452, 0.892)'}</T>
					<T x={764} y={232} a="start" c="orange" b>= 0.540</T>
					<T x={720} y={314} c="green" b>different directions, same 1-radian gap: same dot product</T>
				</G>
			</>
		);
	},
};

/* 5d ── the jump and the smooth wave ────────────────────────────────────── */
const SM = Array.from({ length: 17 }, (_, t) => Math.sin((2 * Math.PI * t) / 16));
const smoothVsJump: Scene = {
	w: 980,
	h: 270,
	dur: 3.6,
	caps: [
		'**Before:** the binary 8s digit is 0 for positions 0 to 7 and 1 for 8 to 15',
		'7 → 8: no change for 7 steps, then the full jump at once',
		'**After:** a smooth wave with the same period, 16',
		'It changes a little at every step, at most 0.38. Orange is positive, blue is negative; both rows repeat every 16 positions, only the shape differs.',
	],
	draw: (s) => (
		<>
			<T x={136} y={18} a="end" c="muted" size={13}>position</T>
			{SM.map((_, t) => (
				<T key={t} x={167 + t * 42} y={18} c="muted" size={13}>{String(t)}</T>
			))}
			<T x={136} y={62} a="end" size={14}>{'before: binary\n(8s digit)'}</T>
			<Cells x={146} y={40} rows={1} cols={17} cw={42} ch={44} cc={(_, t) => (t >= 8 && t < 16 ? 'orange' : 'grey')} v={(_, t) => (t >= 8 && t < 16 ? 60 : 4)} t={(_, t) => (t >= 8 && t < 16 ? '1' : '0')} />
			<Frame x={146 + 7 * 42} y={36} w={84} h={52} o={s >= 1} />
			<G o={s >= 1}>
				<T x={482} y={106} c="red" size={14}>7 → 8: no change for 7 steps, then the full jump at once</T>
			</G>
			<G o={s >= 2}>
				<T x={136} y={166} a="end" size={14}>{'after: smooth wave\n(same period, 16)'}</T>
				<Cells x={146} y={144} rows={1} cols={17} cw={42} ch={44} size={11.5} cc={(_, t) => (Math.abs(SM[t]) < 0.01 ? 'grey' : SM[t] > 0 ? 'orange' : 'blue')} v={(_, t) => 4 + Math.abs(rd(SM[t])) * 58} t={(_, t) => fx(rd(SM[t]) === 0 ? 0 : SM[t])} d={(_, t) => t * 0.05} o={() => (s >= 2 ? 1 : 0)} />
			</G>
			<G o={s >= 3}>
				<T x={482} y={212} c="green" size={14}>changes a little at every step (at most 0.38)</T>
				<T x={482} y={248} c="muted" size={13}>orange = positive, blue = negative. Both rows repeat every 16 positions; only the shape differs.</T>
			</G>
		</>
	),
};

/* 5e ── fast and slow, binary and sinusoids ─────────────────────────────── */
const SP: [Hue, number, string][] = [['red', 1, 'pair 0: speed 1, repeats every 6.3'], ['orange', 0.1, 'pair 1: speed 0.1, repeats every 62.8'], ['green', 0.01, 'pair 2: speed 0.01, repeats every 628'], ['violet', 0.001, 'pair 3: speed 0.001, repeats every 6,283']];
const speeds: Scene = {
	w: 980,
	h: 500,
	dur: 3.4,
	caps: [
		'**Binary:** the first digits change slowly, the last ones fast, and every row jumps',
		'**Sinusoids** ($d = 8$): pair 0 (numbers 1–2) turns fast, speed 1. Over 64 positions it turns ten times.',
		'Pair 1 (numbers 3–4) is 10 times slower: it repeats every 62.8 positions',
		'Pair 2 (numbers 5–6), speed 0.01, only rises slowly here',
		'Pair 3 (numbers 7–8), speed 0.001, has barely started. The same plan as binary, slow numbers and fast numbers, but every wave is smooth.',
	],
	draw: (s) => {
		const X = (t: number) => 100 + t * 9.6;
		const Y = (v: number) => 386 - v * 84;
		return (
			<>
				<Num x={18} y={16} n="1" c="orange" hot={s === 0} />
				<T x={36} y={16} a="start" b>binary: the first digits change slowly, the last ones fast; every row jumps</T>
				{[32, 16, 8, 4, 2, 1].map((v, r) => {
					const y = 44 + r * 34;
					const pts: [number, number][] = [];
					for (let t = 0; t < 64; t += v) {
						const q = y + ((t / v) % 2 ? 2 : 24);
						pts.push([X(t), q], [X(t + v), q]);
					}
					return (
						<g key={v}>
							{Array.from({ length: 32 / v }, (_, i) => (
								<rect key={i} x={X(v * (2 * i + 1))} y={y + 2} width={rd(v * 9.6)} height={22} fill="var(--fig-orange)" fillOpacity={0.45} />
							))}
							<Curve pts={pts} c="violet" w={1.8} on slow />
							<T x={92} y={y + 13} a="end" size={12.5}>{`${v}s digit`}</T>
							<T x={X(64) + 10} y={y + 13} a="start" c="violet" size={12.5}>{`repeats every ${v * 2}`}</T>
						</g>
					);
				})}
				<G o={s >= 1}>
					<Num x={18} y={272} n="2" c="orange" hot={s >= 1} />
					<T x={36} y={272} a="start" b>sinusoids (d = 8): the first pairs turn fast, the last ones slow; every wave is smooth</T>
					<Line p={[X(0), Y(0), X(64), Y(0)]} />
					<Line p={[X(0), Y(1), X(0), Y(-1)]} />
					{[1, 0, -1].map((v) => (
						<T key={v} x={92} y={Y(v)} a="end" c="muted" size={12.5}>{fx(v, 1)}</T>
					))}
					{[0, 10, 20, 30, 40, 50, 60].map((t) => (
						<T key={t} x={X(t)} y={484} c="muted" size={12.5}>{String(t)}</T>
					))}
				</G>
				{SP.map(([c, w, t], i) => (
					<g key={t}>
						<Curve pts={sample(0, 64, i ? 100 : 420, (p) => [X(p), Y(Math.sin(w * p))])} c={c} on={s >= 1 + i} slow o={s < 4 && s !== 1 + i ? 0.35 : 1} />
						<G o={s >= 1 + i}>
							<T x={X(64) + 10} y={312 + i * 40} a="start" c={c} size={12.5}>{t.replace(', ', ',\n')}</T>
						</G>
					</g>
				))}
			</>
		);
	},
};

/* 6 ── the same distance, the same dot product ──────────────────────────── */
const sameDistance: Scene = {
	w: 980,
	h: 320,
	dur: 3.8,
	caps: [
		'The codes of positions 2 and 3, and of positions 100 and 101 ($d = 4$: pair 1 has speed 1, pair 2 has speed 0.01). Every slot holds a different number.',
		'Pair 1 gives 0.540 in both places: $\\cos(1 \\times 1)$',
		'Pair 2 gives 1.000 in both places: $\\cos(0.01 \\times 1)$',
		'The total is 1.540 both times',
		"Each pair's hands are turned by the same angle (speed × 1 step), so every pair gives the same cos. Counting gave 6 and 10,100.",
	],
	draw: (s) => {
		const B: [number, Hue, string, string, string[], string[], string, string][] = [
			[20, 'blue', '2', '3', ['0.909', '−0.416', '0.020', '1.000'], ['0.141', '−0.990', '0.030', '1.000'], '0.909·0.141 + (−0.416)·(−0.990)', '0.020·0.030 + 1.000·1.000'],
			[510, 'orange', '100', '101', ['−0.506', '0.862', '0.841', '0.540'], ['0.452', '0.892', '0.847', '0.532'], '(−0.506)·0.452 + 0.862·0.892', '0.841·0.847 + 0.540·0.532'],
		];
		return (
			<>
				{B.map(([x, c, a, b, va, vb, e1, e2], i) => (
					<g key={a}>
						<Num x={x} y={18} n={String(i + 1)} c={c} />
						<T x={x + 18} y={18} a="start" b c={c}>{`positions ${a} and ${b}: one step apart`}</T>
						<T x={x + 122} y={50} c="muted" size={13}>pair 1</T>
						<T x={x + 246} y={50} c="muted" size={13}>pair 2</T>
						<T x={x + 50} y={78} a="end" math>{`p_{${a}}`}</T>
						<T x={x + 50} y={118} a="end" math>{`p_{${b}}`}</T>
						<Row x={x + 60} y={62} cw={62} vals={va} cs={[c, c, 'green', 'green']} strong={(j) => s === 0 || s > 2 || (s === 1 ? j < 2 : j > 1)} />
						<Row x={x + 60} y={102} cw={62} vals={vb} cs={[c, c, 'green', 'green']} strong={(j) => s === 0 || s > 2 || (s === 1 ? j < 2 : j > 1)} />
						<G o={s >= 1}>
							<T x={x + 10} y={164} a="start" c={c} size={13.5}>{`pair 1:  ${e1} = 0.540 = cos(1 × 1)`}</T>
						</G>
						<G o={s >= 2}>
							<T x={x + 10} y={194} a="start" c="green" size={13.5}>{`pair 2:  ${e2} = 1.000 = cos(0.01 × 1)`}</T>
						</G>
						<G o={s >= 3}>
							<T x={x + 10} y={228} a="start" b size={17}>{'total:  p · p = 1.540'}</T>
						</G>
					</g>
				))}
				<Line p={[488, 10, 488, 240]} />
				<G o={s >= 4}>
					<T x={490} y={282} c="violet">{"Different numbers in every slot, but each pair's hands are turned by the same angle (speed × 1 step),\nso every pair gives the same cos and the total is the same: 1.540. Counting gave 6 and 10,100."}</T>
				</G>
			</>
		);
	},
};

/* 7 ── absolute and relative position ───────────────────────────────────── */
const SENT = ['a', 'new', 'store', 'opened', 'beside', 'the', 'new', 'mall'];
const sentHue = (i: number): Hue => (i === 1 || i === 2 ? 'green' : i > 5 ? 'orange' : 'grey');
const absRel: Scene = {
	w: 960,
	h: 560,
	dur: [2.6, 4.4, 4.4, 4, 4, 4],
	caps: [
		'*new store* sits at positions 2 and 3, *new mall* at 7 and 8',
		'**Absolute position:** a token’s number, counted from the start. The two *new*s are the same word, but they get different numbers.',
		'**Relative position:** the distance from one token to another. From *new*, the next word is always 1 step away.',
		'**Relative helps:** the rule "1 step to the right" is learned once and works at 2 → 3 and at 7 → 8',
		'**Absolute helps:** the two phrases look the same from up close; their place in the sentence shows their roles',
		'**Both help:** distance for the links between nearby words, place for each word’s role in the whole sentence',
	],
	draw: (s) => (
		<>
			{SENT.map((w, i) => (
				<g key={i}>
					<T x={60 + i * 120} y={18} size={s === 1 && sentHue(i) !== 'grey' ? 19 : 14} b={s === 1 && sentHue(i) !== 'grey'} c={s === 1 && sentHue(i) !== 'grey' ? 'violet' : 'muted'}>{String(i + 1)}</T>
					<Box x={60 + i * 120} y={50} w={106} h={36} c={sentHue(i)} b={sentHue(i) !== 'grey'} hot={s === 4 && sentHue(i) !== 'grey'}>{w}</Box>
				</g>
			))}
			{([[1, 'green'], [6, 'orange']] as [number, Hue][]).map(([i, c]) => (
				<g key={i}>
					<Arr p={[60 + i * 120, 72, 60 + (i + 1) * 120, 72]} bend={-16} c={c} w={2.6} on={s >= 2} flow={s === 2 || s === 3} />
					<G o={s >= 2}>
						<T x={120 + i * 120} y={114} c={c} b size={14}>1 step</T>
					</G>
				</g>
			))}
			<G o={s >= 1}>
				<Panel x={6} y={136} w={466} h={178} c="violet" hot={s === 1} />
				<T x={22} y={158} a="start" c="violet" b size={17}>Absolute position</T>
				<T x={22} y={186} a="start" b size={14}>{"A token's number, counted from the start of the sequence."}</T>
				<T x={22} y={212} a="start" c="green" size={14}>new store  →  positions 2 and 3</T>
				<T x={22} y={234} a="start" c="orange" size={14}>new mall  →  positions 7 and 8</T>
				<T x={22} y={262} a="start" size={14}>{'The two "new"s get different numbers: 2 and 7.'}</T>
				<T x={22} y={292} a="start" c="violet" size={14}>It answers: where in the sentence is this token?</T>
			</G>
			<G o={s >= 2}>
				<Panel x={488} y={136} w={466} h={178} c="blue" hot={s === 2} />
				<T x={504} y={158} a="start" c="blue" b size={17}>Relative position</T>
				<T x={504} y={186} a="start" b size={14}>The distance from one token to another.</T>
				<T x={504} y={212} a="start" c="green" size={14}>new → store  =  1 step</T>
				<T x={504} y={234} a="start" c="orange" size={14}>new → mall  =  1 step</T>
				<T x={504} y={262} a="start" size={14}>{'From "new" the next word is always 1 step away.'}</T>
				<T x={504} y={292} a="start" c="blue" size={14}>It answers: how far apart are these two tokens?</T>
			</G>
			<G o={s >= 3}>
				<T x={480} y={342} b size={17}>When each one helps</T>
			</G>
			{([
				['Relative helps', 'blue', 'Nearby words are usually the\nmost related.', '"new" describes the word right\nafter it. The rule "1 step to the\nright" is learned once and works\nat 2 → 3 and at 7 → 8.'],
				['Absolute helps', 'violet', 'When the same pattern repeats,\nplace tells the copies apart.', 'Place in the sentence shows the\nroles: the first one (2–3) is the\nsubject, the second (7–8) is\nwhat it is next to.'],
				['Both help', 'green', "Distance for nearby links,\nplace for each word's role.", '"new" goes with the noun 1 step\nafter it, and the noun near the\nstart is the one that opened.'],
			] as [string, Hue, string, string][]).map(([h, c, b, t], i) => (
				<G key={h} o={s >= 3 + i}>
					<Panel x={6 + i * 320} y={364} w={308} h={188} c={c} hot={s === 3 + i} />
					<T x={20 + i * 320} y={386} a="start" c={c} b size={16}>{h}</T>
					<T x={20 + i * 320} y={424} a="start" b size={14}>{b}</T>
					<T x={20 + i * 320} y={496} a="start" size={14}>{t}</T>
				</G>
			))}
		</>
	),
};

/* 8 ── adding word and position ─────────────────────────────────────────── */
const adding: Scene = {
	w: 1056,
	h: 350,
	dur: 3.8,
	caps: [
		'Word A $[0.6, 0.8]$ plus position P $[0.8, 0.6]$ ends at $[1.4, 1.4]$',
		'Word B $[0.8, 0.6]$ plus position Q $[0.6, 0.8]$ ends at the same point: if they share directions, a sum hides its parts.',
		'In separate directions, nothing is lost: the sum is the two parts side by side',
		'A learned matrix can keep some directions and drop others. Keep numbers 1–2, and it reads the word.',
		'Keep numbers 3–4, and it reads the position',
		'Many dimensions give room for both: two random directions in 512 dimensions are almost perpendicular (average |cos| 0.04)',
	],
	draw: (s) => {
		const P = (a: number, b: number): [number, number] => [30 + a * 138, 262 - b * 138];
		const ar = (a: [number, number], b: [number, number]) => [...a, ...b] as [number, number, number, number];
		const o = P(0, 0);
		const e = P(1.4, 1.4);
		return (
			<>
				<Num x={16} y={18} n="1" c="orange" hot={s < 2} />
				<T x={32} y={18} a="start" b size={14}>if they share directions, a sum hides its parts</T>
				<Arr p={ar(o, P(0.6, 0.8))} c="blue" w={3} />
				<Arr p={ar(P(0.6, 0.8), e)} c="orange" w={3} d={0.5} />
				<Arr p={ar(o, P(0.8, 0.6))} c="blue" w={3} dash on={s >= 1} />
				<Arr p={ar(P(0.8, 0.6), e)} c="orange" w={3} dash on={s >= 1} d={0.5} />
				<circle cx={rd(e[0])} cy={rd(e[1])} r={7} fill="var(--fig-red)" />
				<T x={e[0] + 14} y={e[1] - 2} a="start" c="red" size={13}>{s >= 1 ? 'both sums\n= [1.4, 1.4]' : '[1.4, 1.4]'}</T>
				<T x={20} y={290} a="start" c="muted" size={12.5}>solid: word A [0.6, 0.8] + position P [0.8, 0.6]</T>
				<T x={20} y={310} a="start" c="muted" size={12.5}>dashed: word B [0.8, 0.6] + position Q [0.6, 0.8]</T>
				<T x={20} y={330} a="start" c="muted" size={12.5}>blue = word, orange = position</T>
				<G o={s >= 2}>
					<Num x={374} y={18} n="2" c="orange" hot={s >= 2 && s < 5} />
					<T x={390} y={18} a="start" b size={14}>in separate directions, nothing is lost</T>
					<T x={478} y={60} a="end" size={13.5}>word x</T>
					<Row x={486} y={46} cw={50} h={28} size={12.5} vals={['0.9', '0.3', '0', '0']} cs="blue" strong={(j) => j < 2} />
					<T x={478} y={96} a="end" size={13.5}>position p_5</T>
					<Row x={486} y={82} cw={50} h={28} size={12.5} vals={['0', '0', '−0.959', '0.284']} cs="orange" strong={(j) => j > 1} />
					<T x={478} y={132} a="end" size={13.5}>x + p_5</T>
					<Row x={486} y={118} cw={50} h={28} size={12.5} vals={['0.9', '0.3', '−0.959', '0.284']} cs={['blue', 'blue', 'orange', 'orange']} />
					<T x={586} y={160} c="muted" size={12.5}>= the two side by side</T>
				</G>
				<G o={s >= 3}>
					<T x={478} y={200} a="end" c="violet" size={13}>keep numbers 1–2</T>
					<Row x={486} y={186} cw={50} h={28} size={12.5} vals={['0.9', '0.3', '0', '0']} cs="blue" strong={(j) => j < 2} />
					<T x={694} y={200} a="start" c="violet" size={13}>{'→ the word'}</T>
				</G>
				<G o={s >= 4}>
					<T x={478} y={236} a="end" c="violet" size={13}>keep numbers 3–4</T>
					<Row x={486} y={222} cw={50} h={28} size={12.5} vals={['0', '0', '−0.959', '0.284']} cs="orange" strong={(j) => j > 1} />
					<T x={694} y={236} a="start" c="violet" size={13}>{'→ the position'}</T>
				</G>
				<G o={s >= 3}>
					<T x={372} y={300} a="start" c="violet" size={13}>{'A learned matrix (W_Q, W_K, W_V) can keep some directions and drop\nothers: that is how a head reads only the word or only the position.'}</T>
				</G>
				<G o={s >= 5}>
					<Num x={806} y={18} n="3" c="orange" hot={s === 5} />
					<T x={822} y={18} a="start" b size={14}>many dimensions: room for both</T>
					<Line p={[806, 252, 1030, 252]} />
					{([[2, 0.64], [4, 0.42], [64, 0.1], [512, 0.04]] as [number, number][]).map(([d, v], i) => (
						<g key={d}>
							<Bar x={814 + i * 55} y={252} w={42} h={v * 290} up c="violet" on={s >= 5} d={i * 0.15} />
							<T x={835 + i * 55} y={240 - v * 290} size={13}>{fx(v)}</T>
							<T x={835 + i * 55} y={268} size={12.5}>{`d = ${d}`}</T>
						</g>
					))}
					<T x={918} y={308} c="muted" size={12.5}>{'average |cos| of two random directions:\nin 512 dimensions they are\nalmost perpendicular'}</T>
				</G>
			</>
		);
	},
};

/* 9 ── the learned table ────────────────────────────────────────────────── */
const learned: Scene = {
	w: 1040,
	h: 380,
	dur: 3.8,
	caps: [
		'A table with one trainable row per position',
		'*dog* at position 5 reads row 5 and adds it',
		'Training changes the rows like any other weight, but row $t$ only learns from tokens that sit at position $t$',
		'Position $L$ has no row: sinusoids still give a code past $L$, a learned table gives nothing, so the input cannot even be built',
		'Late rows get less training. In BERT, positions 0–127 are reached in 100% of the steps…',
		'…and positions 128–511 in only 10%, because 90% of the steps use length 128',
	],
	draw: (s) => {
		const rows: [string, string[]][] = [['p_0', ['0.7', '−0.4', '0.2', '0.5']], ['p_1', ['0.4', '0.7', '0.6', '0.8']], ['p_2', ['−0.9', '−0.1', '0.1', '−0.8']], ['⋮', []], ['p_5', ['−0.9', '0.6', '0.9', '0.5']], ['⋮', []], ['p_{L−1}', ['−0.3', '0.4', '−0.4', '0.4']]];
		return (
			<>
				<Num x={16} y={18} n="1" c="orange" hot={s < 3} />
				<T x={32} y={18} a="start" b size={14}>one trainable row per position</T>
				{rows.map(([n, v], i) => (
					<g key={i}>
						<T x={66} y={62 + i * 38} a="end" size={14} c={i === 4 && s >= 1 ? 'red' : 'text'}>{n}</T>
						{v.length > 0 && <Row x={76} y={48 + i * 38} cw={42} h={28} size={12.5} vals={v} cs="orange" strong={() => i === 4 && s >= 1} />}
					</g>
				))}
				<Frame x={72} y={196} w={176} h={36} o={s >= 1} />
				<G o={s >= 1}>
					<Box x={306} y={150} w={80} h={30} c="blue" b size={14}>dog</Box>
					<T x={306} y={126} c="muted" size={12}>position 5</T>
				</G>
				<Arr p={[306, 168, 254, 210]} bend={-12} c="red" on={s === 1} flow />
				<Arr p={[306, 168, 254, 210]} bend={-12} c="green" on={s >= 2} flow={s === 2} />
				<G o={s >= 1}>
					<T x={262} y={236} a="start" c={s >= 2 ? 'green' : 'red'} size={12.5}>{s >= 2 ? 'only its own\nrow learns' : 'reads row 5,\nadds it'}</T>
				</G>
				<G o={s >= 2}>
					<T x={20} y={344} a="start" c="muted" size={12.5}>{'Training changes the rows like any other weight.\nRow t only learns from tokens that sit at position t.'}</T>
				</G>
				<G o={s >= 3}>
					<Num x={396} y={18} n="2" c="orange" hot={s === 3} />
					<T x={412} y={18} a="start" b size={14}>position L has no row</T>
					{([['p_{L−2}', ['−0.4', '0.5', '0.9', '0.9']], ['p_{L−1}', ['0.7', '0.7', '0.4', '0.1']]] as [string, string[]][]).map(([n, v], i) => (
						<g key={n}>
							<T x={456} y={70 + i * 40} a="end" size={14}>{n}</T>
							<Row x={466} y={54 + i * 40} cw={42} vals={v} size={12.5} cs="orange" />
						</g>
					))}
					<Line p={[400, 136, 640, 136]} c="red" w={2} />
					<T x={646} y={136} a="start" c="red" size={12.5}>{'end of\ntable'}</T>
					{['p_L', 'p_{L+1}'].map((n, i) => (
						<g key={n}>
							<T x={456} y={164 + i * 42} a="end" size={14}>{n}</T>
							<Box x={550} y={164 + i * 42} w={168} h={32} c="red" dash fill="transparent" b size={14}>no row</Box>
						</g>
					))}
					<T x={396} y={284} a="start" c="muted" size={12.5}>{'Sinusoids still give a code past L\n(the model reads it badly). A learned table gives\nnothing: the input cannot even be built.\nGPT-2: L = 1,024.  BERT: L = 512.'}</T>
				</G>
				<G o={s >= 4}>
					<Num x={736} y={18} n="3" c="orange" hot={s >= 4} />
					<T x={752} y={18} a="start" b size={14}>late rows get less training (BERT)</T>
					<Line p={[762, 280, 1030, 280]} />
					<Bar x={762} y={280} w={66} h={200} up c="green" on={s >= 4} />
					<T x={795} y={66} c="green" b>100%</T>
					<Bar x={829} y={280} w={200} h={20} up c="red" on={s >= 5} />
					<G o={s >= 5}>
						<T x={928} y={246} c="red" b>10%</T>
						<T x={896} y={344} c="muted" size={12.5}>90% of steps use length 128, 10% use 512</T>
					</G>
					{([['0', 762], ['128', 829], ['512', 1028]] as [string, number][]).map(([t, x]) => (
						<T key={t} x={x} y={296} size={13}>{t}</T>
					))}
					<T x={896} y={318} c="muted" size={12.5}>position</T>
					<T x={744} y={180} rot={-90} c="muted" size={12.5}>share of training steps that reach it</T>
				</G>
			</>
		);
	},
};

const scenes = { twoDogs, counting, divideLength, binary, hand, handToWave, dotProduct, smoothVsJump, speeds, sameDistance, absRel, adding, learned };

export default function Lesson5({ scene, ...rest }: FigureProps & { scene: keyof typeof scenes }) {
	return <FigurePlayer scene={scenes[scene]} {...rest} />;
}
