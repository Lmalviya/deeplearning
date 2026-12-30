/** Figures for the DPO variants page: ORPO and KTO. All numbers come from the note's worked examples. */
import FigurePlayer, { type FigureProps } from './FigurePlayer';
import { Arr, Bar, Box, Cells, G, Panel, T, hue, type Hue, type Scene } from './kit';
import { Curve, Line, Row, rd, sample } from './plots';

/* 1 ── two stages become one ────────────────────────────────────────────── */
const stages: Scene = {
	w: 980,
	h: 410,
	dur: 4,
	caps: [
		'**DPO, stage 1.** The base model learns to answer from good examples. The result is the SFT model.',
		'**DPO, stage 2.** The SFT model is trained again, now on chosen / rejected pairs',
		'During stage 2 a frozen copy of the SFT model stays in memory. It stops the policy from drifting too far.',
		'**ORPO** starts from the same base model, but one loss holds both lessons: the SFT term and the preference term',
		'One stage and one model. The SFT term does the job of the reference model, so no frozen copy is needed.',
	],
	draw: (s) => (
		<>
			<T x={20} y={22} a="start" b size={17} c="blue">DPO</T>
			<Box x={90} y={90} w={120} h={50}>base model</Box>
			<Arr p={[152, 90, 208, 90]} />
			<Box x={280} y={90} w={140} h={50} c="blue" b hot={s === 0}>SFT</Box>
			<T x={280} y={48} c="muted" size={13}>stage 1</T>
			<Arr p={[352, 90, 408, 90]} />
			<Box x={470} y={90} w={120} h={50}>SFT model</Box>
			<G o={s >= 1}>
				<Arr p={[532, 90, 588, 90]} on={s >= 1} />
				<Box x={680} y={90} w={180} h={50} c="blue" b hot={s === 1}>preference pass</Box>
				<T x={680} y={48} c="muted" size={13}>stage 2</T>
				<Arr p={[772, 90, 828, 90]} on={s >= 1} />
				<Box x={895} y={90} w={130} h={50} c="green">aligned model</Box>
			</G>
			<G o={s >= 2}>
				<Arr p={[470, 116, 588, 170]} bend={-16} on={s >= 2} dash />
				<Box x={680} y={174} w={180} h={42} frozen hot={s === 2} size={14.5}>reference model</Box>
				<Arr p={[680, 152, 680, 118]} on={s >= 2} />
				<T x={895} y={174} c="red" b size={14}>{'2 stages,\n2 models in memory'}</T>
			</G>
			<Line p={[20, 222, 960, 222]} o={s >= 3 ? 0.4 : 0} />
			<G o={s >= 3}>
				<T x={20} y={250} a="start" b size={17} c="orange">ORPO</T>
				<Box x={90} y={312} w={120} h={50}>base model</Box>
				<Arr p={[152, 312, 208, 312]} on={s >= 3} />
				<Panel x={212} y={276} w={556} h={72} c="orange" hot={s === 3} />
				<Box x={350} y={312} w={240} h={44} c="blue">SFT term</Box>
				<T x={490} y={312} b size={22}>+</T>
				<Box x={630} y={312} w={240} h={44} c="violet">preference term</Box>
				<T x={490} y={262} c="muted" size={13}>one stage, one loss</T>
				<Arr p={[772, 312, 828, 312]} on={s >= 3} />
				<Box x={895} y={312} w={130} h={50} c="green">aligned model</Box>
			</G>
			<G o={s >= 4}>
				<T x={350} y={376} c="blue" size={14}>also holds the model in place</T>
				<T x={895} y={376} c="green" b size={14}>{'1 stage,\n1 model in memory'}</T>
			</G>
		</>
	),
};

/* 2 ── from tokens to one loss ──────────────────────────────────────────── */
const CH = ['0.8', '0.5', '0.9'];
const RE = ['0.6', '0.3', '0.4'];
const tokens: Scene = {
	w: 1000,
	h: 400,
	dur: 4,
	caps: [
		'Two answers to the same prompt, three tokens each. Every cell is the probability the model gives to that token.',
		'**Average the log-probs.** Now each answer has one number instead of three',
		'**Turn it back into a probability** with $P = \\exp(\\text{average})$. This is the typical token probability of the answer.',
		'**Turn P into odds** with $P / (1 - P)$: 2.46 for the chosen answer and 0.71 for the rejected one',
		'**The preference term** compares the two odds. The chosen odds are 3.46 times larger, which gives a loss of 0.254.',
		'**The SFT term** uses only the chosen tokens. It is the usual cross-entropy, 0.341.',
		'**Add them** with $\\lambda = 0.1$: $0.341 + 0.1 \\times 0.254 = 0.366$',
	],
	draw: (s) => {
		const line = (y: number, name: string, c: Hue, v: string[], n: string[]) => (
			<g>
				<T x={14} y={y} a="start" b c={c}>{name}</T>
				<Row x={100} y={y - 20} cw={56} h={40} vals={v} cs={c} size={15} />
				{n.map((t, i) => (
					<G key={i} o={s >= i + 1}>
						<Arr p={[[274, 436, 566][i], y, [330, 482, 612][i], y]} on={s >= i + 1} c={c} />
						<Box x={[382, 524, 654][i]} y={y} w={[100, 80, 80][i]} h={40} c={c} b hot={s === i + 1}>{t}</Box>
					</G>
				))}
			</g>
		);
		return (
			<>
				<T x={184} y={160} c="muted" size={13}>one number per token</T>
				{['average log-prob', 'P', 'odds'].map((t, i) => (
					<G key={t} o={s >= i + 1}>
						<T x={[382, 524, 654][i]} y={160} c="muted" size={13}>{t}</T>
					</G>
				))}
				{line(206, 'chosen', 'green', CH, ['−0.341', '0.711', '2.46'])}
				{line(316, 'rejected', 'red', RE, ['−0.877', '0.416', '0.71'])}
				<G o={s >= 1}>
					<T x={518} y={372} c="muted" size={13}>one number per answer</T>
					<Line p={[332, 354, 696, 354]} />
				</G>
				<G o={s >= 4}>
					<Arr p={[698, 206, 778, 248]} on={s >= 4} c="green" />
					<Arr p={[698, 316, 778, 274]} on={s >= 4} c="red" />
					<Box x={876} y={261} w={190} h={64} c="violet" hot={s === 4}>{'preference term\n0.254'}</Box>
				</G>
				<G o={s >= 5}>
					<Arr p={[184, 144, 184, 88]} on={s >= 5} c="blue" />
					<Box x={184} y={54} w={190} h={64} c="blue" hot={s === 5}>{'SFT term\n0.341'}</Box>
				</G>
				<G o={s >= 6}>
					<Arr p={[282, 54, 758, 54]} on={s >= 6} c="blue" />
					<Arr p={[876, 226, 876, 90]} on={s >= 6} c="violet" />
					<T x={908} y={160} a="start" c="violet" b>× 0.1</T>
					<Box x={876} y={54} w={230} h={68} c="orange" b hot={s === 6}>{'ORPO loss\n0.366'}</Box>
				</G>
			</>
		);
	},
};

/* 3 ── average or product ───────────────────────────────────────────────── */
const GM = Math.cbrt(0.8 * 0.5 * 0.9);
const average: Scene = {
	w: 980,
	h: 390,
	dur: 4,
	caps: [
		'The chosen answer has three tokens. Their product is 0.36, and their average (in log space) gives 0.71.',
		'**Let us say the answer goes on** with tokens just as likely as these. The product shrinks with every new token and is soon almost 0.',
		'**The average stays at 0.71.** The tokens are just as likely as before, only the answer is longer. So the average does not punish length.',
	],
	draw: (s) => {
		const X = (n: number) => 90 + (n / 30) * 700;
		const Y = (p: number) => 310 - p * 280;
		return (
			<>
				<Line p={[X(0), Y(1), X(0), Y(0)]} />
				<Line p={[X(0), Y(0), X(30), Y(0)]} />
				{[0, 0.5, 1].map((v) => (
					<T key={v} x={78} y={Y(v)} a="end" c="muted" size={13}>{v.toFixed(1)}</T>
				))}
				{[3, 10, 20, 30].map((n) => (
					<T key={n} x={X(n)} y={330} c="muted" size={13}>{String(n)}</T>
				))}
				<T x={X(15)} y={362} c="muted" size={13}>tokens in the answer</T>
				<T x={24} y={170} rot={-90} c="muted" size={13}>probability used for the answer</T>
				<Curve pts={sample(3, 30, 60, (n) => [X(n), Y(GM ** n)])} c="red" w={3.2} on={s >= 1} slow />
				<Curve pts={[[X(3), Y(GM)], [X(30), Y(GM)]]} c="green" w={3.2} on={s >= 2} slow />
				<circle cx={X(3)} cy={Y(GM)} r={6} fill={hue('green')} />
				<circle cx={X(3)} cy={Y(0.36)} r={6} fill={hue('red')} />
				<T x={X(3)} y={Y(GM) - 20} c="green" b size={14}>average 0.71</T>
				<T x={X(3) + 14} y={Y(0.36) - 10} a="start" c="red" b size={14}>product 0.36</T>
				<G o={s >= 1} d={1}>
					<T x={X(30) + 14} y={Y(0) - 14} a="start" c="red" b size={14}>{'product:\nalmost 0'}</T>
				</G>
				<G o={s >= 2} d={1}>
					<T x={X(30) + 14} y={Y(GM)} a="start" c="green" b size={14}>{'average:\nstill 0.71'}</T>
				</G>
			</>
		);
	},
};

/* 4 ── where z0 comes from ──────────────────────────────────────────────── */
const GRID = [
	['+0.35', '', '+0.2'],
	['+0.1', '−0.40', ''],
	['', '0.0', '+0.40'],
];
const grid: Scene = {
	w: 1000,
	h: 380,
	dur: 4,
	caps: [
		'**One batch, three rows.** Prompts are on the left and answers are on top. A cell means: this answer, given to this prompt.',
		'**The diagonal holds the real rows.** Each answer sits with its own prompt, and its $r$ is what the 👍 or 👎 label is about',
		'**Now move the answers by one row.** Each prompt gets an answer to another question. These pairs make no sense, so no label applies to them.',
		'Their average says how much $r$ rises for **answers in general**. This is the baseline $z_0 = 0.1$, and it is frozen for this step.',
		'**Every real row is compared with this one baseline.** 👍 should be above it, 👎 below it.',
	],
	draw: (s) => {
		const X = 200;
		const Y = 70;
		const cw = 116;
		const ch = 78;
		const diag = (i: number, j: number) => i === j;
		const shown = (i: number, j: number) => (diag(i, j) ? s >= 1 : s >= 2 && GRID[i][j] !== '');
		return (
			<>
				{['“Paris .”', '“5 .”', '“Hello !”'].map((t, j) => (
					<T key={t} x={X + (j + 0.5) * cw} y={46} b size={15}>{t}</T>
				))}
				<T x={X + 1.5 * cw} y={16} c="muted" size={13}>answers</T>
				{['“Capital of France?”', '“What is 2+2?”', '“Greet the user”'].map((t, i) => (
					<T key={t} x={X - 14} y={Y + (i + 0.5) * ch} a="end" b size={15}>{t}</T>
				))}
				<Cells x={X} y={Y} rows={3} cols={3} cw={cw} ch={ch} gap={6} size={18} b t={(i, j) => (shown(i, j) ? GRID[i][j] : '')} cc={(i, j) => (!shown(i, j) ? 'grey' : diag(i, j) ? (i === 1 ? 'red' : 'green') : 'violet')} v={(i, j) => (shown(i, j) ? 28 : 5)} />
				<G o={s >= 1}>
					{['👍', '👎', '👍'].map((t, i) => (
						<T key={i} x={X + i * cw + 20} y={Y + i * ch + 20} size={14}>{t}</T>
					))}
				</G>
				<T x={X + 1.5 * cw} y={330} c="muted" size={13}>number in a cell: r</T>
				<G o={s >= 2}>
					<T x={X + 1.5 * cw} y={354} c="violet" b size={14}>violet: wrong prompt on purpose</T>
				</G>
				<G o={s >= 3}>
					<Box x={794} y={110} w={356} h={76} c="violet" hot={s === 3} b size={17}>{'average of the violet cells: z_0\n(0.2 + 0.1 + 0.0) / 3 = 0.1'}</Box>
				</G>
				<G o={s >= 4}>
					{[
						['“Paris .”', '0.35 is above 0.1', 'green'],
						['“5 .”', '−0.40 is below 0.1', 'red'],
						['“Hello !”', '0.40 is above 0.1', 'green'],
					].map(([a, b, c], i) => (
						<g key={a}>
							<T x={630} y={196 + i * 36} a="start" b>{a}</T>
							<T x={730} y={196 + i * 36} a="start" c={c as Hue} b>{b}</T>
						</g>
					))}
					<T x={630} y={312} a="start" c="muted" size={14}>all three are on the correct side</T>
				</G>
			</>
		);
	},
};

/* 5 ── the baseline on a line ───────────────────────────────────────────── */
const baseline: Scene = {
	w: 980,
	h: 440,
	dur: 4.5,
	caps: [
		'**Each answer sits at its r.** To the right of 0, the policy likes it more than at the start. To the left, less.',
		'**The baseline** $z_0 = 0.1$ is where answers in general sit',
		'**What counts is the distance from the baseline.** Training pushes 👍 answers to the right of it and 👎 answers to the left.',
		'**Now let us say the model becomes more confident about everything.** Start from the same picture…',
		'…and move every answer by +0.2. The baseline moves too, so the distances are the same and **the loss does not change**. Looking at r alone, “Paris” would seem to have improved.',
	],
	draw: (s) => {
		const X = (r: number) => 60 + ((r + 0.6) / 1.4) * 860;
		const rowAt = (y: number, dist: boolean, z: boolean, k: number) => {
			const f = (v: number) => (v < 0 ? '−' : '+') + Math.abs(v).toFixed(2);
			return (
				<>
					<Line p={[X(-0.6), y, X(0.8), y]} w={2} />
					{[-0.4, -0.2, 0, 0.2, 0.4, 0.6].map((v) => (
						<g key={v}>
							<Line p={[X(v), y - 5, X(v), y + 5]} />
							<T x={X(v)} y={y + 84} c="muted" size={12.5}>{v === 0 ? '0' : f(v).slice(0, -1)}</T>
						</g>
					))}
					<G x={rd(X(k) - X(0))}>
						<G o={z}>
							<Line p={[X(0.1), y - 52, X(0.1), y + 66]} c="violet" w={2.4} dash />
							<T x={X(0.1)} y={y - 64} c="violet" b>{`z_0 = ${(0.1 + k).toFixed(1)}`}</T>
						</G>
						{([['👎 “5 .”', -0.4, 'red', 'middle', 0], ['👍 “Paris .”', 0.35, 'green', 'end', 8], ['👍 “Hello !”', 0.4, 'green', 'start', -8]] as [string, number, Hue, 'middle' | 'end' | 'start', number][]).map(([t, r, c, a, dx]) => (
							<g key={t}>
								<circle cx={X(r)} cy={y} r={8} fill={hue(c)} />
								<T x={X(r) + dx} y={y - 28} a={a} c={c} b size={14}>{`${t} ${f(r + k)}`}</T>
							</g>
						))}
						<G o={dist}>
							<Arr p={[X(0.1), y + 28, X(0.35), y + 28]} c="green" on={dist} w={2.4} />
							<T x={X(0.35) + 10} y={y + 28} a="start" c="green" b size={13}>0.25 above</T>
							<Arr p={[X(0.1), y + 54, X(0.4), y + 54]} c="green" on={dist} w={2.4} />
							<T x={X(0.4) + 10} y={y + 54} a="start" c="green" b size={13}>0.30 above</T>
							<Arr p={[X(0.1), y + 40, X(-0.4), y + 40]} c="red" on={dist} w={2.4} />
							<T x={X(-0.4) - 10} y={y + 40} a="end" c="red" b size={13}>0.50 below</T>
						</G>
					</G>
				</>
			);
		};
		return (
			<>
				{rowAt(100, s >= 2, s >= 1, 0)}
				<Line p={[40, 212, 940, 212]} o={s >= 3 ? 0.4 : 0} />
				<G o={s >= 3}>
					<T x={40} y={238} a="start" b size={14}>every answer rises by 0.2</T>
					{rowAt(326, s >= 3, true, s >= 4 ? 0.2 : 0)}
				</G>
			</>
		);
	},
};

/* 6 ── the push gets weaker ─────────────────────────────────────────────── */
const sg = (d: number) => 1 / (1 + Math.exp(-0.1 * d));
const push: Scene = {
	w: 980,
	h: 460,
	dur: 4.5,
	caps: [
		'**A 👍 answer moves along this curve.** The further it is above the baseline, the lower its loss. Here $\\beta = 0.1$.',
		'**At the baseline** the curve is steep, so the push is strongest: 0.025',
		'**20 above the baseline** the curve is already flatter, and the push is less than half: 0.0105',
		'**49 above the baseline** the curve is almost flat. The push is only 0.0007, about 35 times weaker. This answer is handled.',
		'**Far below the baseline** the curve is flat too. A 👍 answer that the model finds very unlikely also gets almost no push.',
	],
	draw: (s) => {
		const X = (d: number) => 100 + ((d + 60) / 120) * 800;
		const Y = (v: number) => 214 - v * 180;
		const B = 400;
		const P: [number, string, Hue][] = [[0, '0.025', 'orange'], [20, '0.0105', 'orange'], [49, '0.0007', 'orange'], [-49, '0.0007', 'red']];
		return (
			<>
				<T x={100} y={14} a="start" b size={14}>loss of a 👍 answer</T>
				<Line p={[X(-60), Y(0), X(60), Y(0)]} />
				<Line p={[X(-60), Y(1), X(-60), Y(0)]} />
				{[0, 0.5, 1].map((v) => (
					<T key={v} x={88} y={Y(v)} a="end" c="muted" size={12.5}>{v.toFixed(1)}</T>
				))}
				<Curve pts={sample(-60, 60, 100, (d) => [X(d), Y(1 - sg(d))])} c="blue" w={3.2} slow />
				<T x={100} y={258} a="start" b size={14}>how hard training pushes it</T>
				<Line p={[X(-60), B, X(60), B]} />
				<Line p={[X(0), Y(1), X(0), B]} c="violet" dash w={1.8} />
				<T x={X(0) + 10} y={Y(1) + 4} a="start" c="violet" b size={13.5}>the baseline z_0</T>
				{P.map(([d, t, c], i) => {
					const w = 0.1 * sg(d) * (1 - sg(d));
					const h = rd((w / 0.025) * 100);
					const on = s >= i + 1;
					return (
						<g key={d}>
							<G o={on}>
								<circle cx={rd(X(d))} cy={rd(Y(1 - sg(d)))} r={7} fill={hue(c)} />
								<T x={X(d) + (d === 0 ? 48 : 0)} y={B - h - (d === 0 ? -14 : 14)} c={c} b size={14}>{t}</T>
							</G>
							<Bar x={rd(X(d)) - 20} y={B} w={40} h={h} c={c} on={on} up />
						</g>
					);
				})}
				{[-49, 0, 20, 49].map((d) => (
					<T key={d} x={X(d)} y={B + 18} c="muted" size={13}>{d < 0 ? `−${-d}` : String(d)}</T>
				))}
				<T x={X(0)} y={B + 44} c="muted" size={13}>distance from the baseline, r − z_0</T>
			</>
		);
	},
};

const scenes = { stages, tokens, average, grid, baseline, push };

export default function LessonDpo({ scene, ...rest }: FigureProps & { scene: keyof typeof scenes }) {
	return <FigurePlayer scene={scenes[scene]} {...rest} />;
}
