/** Animations for "Multi-Head Attention". Labels and numbers come from the note's own figures. */
import FigurePlayer, { type FigureProps } from './FigurePlayer';
import { Arr, Bar, Box, Cells, G, Panel, T, type Hue, type Scene } from './kit';

/* 1 ── one weight distribution vs two ────────────────────────────────────── */
const averaging: Scene = {
	w: 900,
	h: 350,
	dur: 3.4,
	caps: [
		'**One head: one weight distribution.** "it" needs both "trophy" and "big", so the weights must split',
		'output $= 0.5\\,v_{\\text{trophy}} + 0.5\\,v_{\\text{big}}$, with $v_{\\text{trophy}} = [1, 0]$ and $v_{\\text{big}} = [0, 1]$',
		'each at half strength: the budget is split',
		'**Two heads: two weight distributions.** Each head can focus sharply on its own target',
		'Head 1 gives $[0.98,\\ 0.02]$, head 2 gives $[0.02,\\ 0.98]$',
		'Concatenate: both kept, side by side',
	],
	draw: (s) => {
		const bars = (x: number, c: Hue, a: number, b: number, on: boolean, len: number) =>
			[
				['trophy', a],
				['big', b],
			].map(([n, v], i) => (
				<g key={n}>
					<T x={x - 8} y={100 + i * 32} a="end">
						{n as string}
					</T>
					<Bar x={x} y={89 + i * 32} w={Math.max(3, (v as number) * len)} h={22} c={c} on={on} />
					<G o={on} d={0.5}>
						<T x={x + (v as number) * len + 9} y={100 + i * 32} a="start" c="muted" size={14}>
							{(v as number).toFixed(2)}
						</T>
					</G>
				</g>
			));
		const pair = (x: number, y: number, c: Hue, a: string, b: string, strong: number) => <Cells x={x} y={y} rows={1} cols={2} cw={48} ch={34} c={c} v={(_, j) => (j === strong ? 55 : strong < 0 ? 40 : 10)} t={(_, j) => (j ? b : a)} size={15} />;
		return (
			<>
				<Panel x={6} y={6} w={426} h={338} />
				<Panel x={452} y={6} w={442} h={338} />
				<T x={24} y={32} a="start" b size={17}>
					One head: one weight distribution
				</T>
				<T x={24} y={62} a="start" c="muted" size={13}>
					{'weights of "it"'}
				</T>
				{bars(100, 'green', 0.5, 0.5, true, 180)}
				<G o={s >= 1}>
					<T x={24} y={180} a="start" math size={18}>
						{'output = 0.5·v_{trophy} + 0.5·v_{big}'}
					</T>
					<T x={24} y={212} a="start" math c="muted">
						{'v_{trophy} = [1, 0],  v_{big} = [0, 1]'}
					</T>
				</G>
				<G o={s >= 1} d={0.6}>
					<T x={88} y={280} a="end">
						output
					</T>
					{pair(98, 263, 'red', '0.50', '0.50', -1)}
				</G>
				<G o={s >= 2}>
					<T x={206} y={280} a="start" c="red" size={14}>
						{'each at half strength:\nthe budget is split'}
					</T>
				</G>
				<G o={s >= 3 ? 1 : 0.12}>
					<T x={470} y={32} a="start" b size={17}>
						Two heads: two weight distributions
					</T>
					<T x={470} y={62} a="start" c="blue" size={14}>
						head 1 weights
					</T>
					<T x={690} y={62} a="start" c="orange" size={14}>
						head 2 weights
					</T>
					{bars(530, 'blue', 0.98, 0.02, s >= 3, 96)}
					{bars(746, 'orange', 0.02, 0.98, s >= 3, 96)}
				</G>
				<G o={s >= 4}>
					<T x={522} y={193} a="end">
						head 1
					</T>
					<T x={738} y={193} a="end">
						head 2
					</T>
				</G>
				<G o={s >= 4} x={s >= 5 ? 28 : 0} y={s >= 5 ? 87 : 0}>
					{pair(530, 176, 'blue', '0.98', '0.02', 0)}
				</G>
				<G o={s >= 4} x={s >= 5 ? -92 : 0} y={s >= 5 ? 87 : 0}>
					{pair(746, 176, 'orange', '0.02', '0.98', 1)}
				</G>
				<G o={s >= 5} d={0.5}>
					<T x={470} y={242} a="start" c="muted">
						concatenate:
					</T>
					<T x={654} y={320} c="green">
						both kept, side by side
					</T>
				</G>
			</>
		);
	},
};

/* 2 ── h heads in parallel, concatenated, times W_O ──────────────────────── */
const HEADS: { y: number; c: Hue; n: string; map: number[][] }[] = [
	{ y: 100, c: 'blue', n: '1', map: [[90, 6, 6, 6, 6], [75, 20, 6, 6, 6], [6, 75, 20, 6, 6], [6, 6, 75, 20, 6], [6, 6, 6, 75, 20]] },
	{ y: 235, c: 'orange', n: '2', map: [0, 1, 2, 3, 4].map(() => [75, 8, 8, 8, 8]) },
	{ y: 375, c: 'violet', n: 'h', map: [[65, 14, 14, 14, 14], [14, 26, 14, 14, 55], [14, 65, 14, 14, 14], [14, 14, 14, 14, 65], [14, 55, 26, 14, 14]] },
];
const architecture: Scene = {
	w: 960,
	h: 450,
	dur: 3.4,
	caps: [
		'Input $X$ feeds $h$ heads in parallel',
		'Each $W$ is $(d, d)$; head 1 uses only its blue columns: $W_Q^{(1)}, W_K^{(1)}, W_V^{(1)}$ are $(d, d_k)$, the other columns belong to the other heads',
		'Each head has its own $N \\times N$ attention map (illustrative, not from a trained model)',
		'… and its own $(N, d_v)$ output',
		'Concat: $(N,\\ h\\,d_v) = (N, d)$',
		'$\\text{MHA}(X) = \\text{Concat}(\\text{head}_1, \\dots, \\text{head}_h)\\, W_O$. Drawn with $d = 8$ and $h = 4$, so each head owns $d_k = 2$ columns',
	],
	draw: (s) => (
		<>
			<Box x={52} y={235} w={82} h={56} math>
				{'X\n(N, d)'}
			</Box>
			{HEADS.map((h, i) => (
				<g key={h.n}>
					<Arr p={[95, 235 + (i - 1) * 10, 150, h.y]} flow={s === 0} />
					<T x={i ? 262 : 262} y={h.y - (i ? 48 : 78)} c={h.c} b>
						{`head ${h.n}`}
					</T>
					{i > 0 && (
						<Box x={262} y={h.y} w={196} h={56} c={h.c} math hot={s === 1}>
							{`W_Q^{(${h.n})}, W_K^{(${h.n})}, W_V^{(${h.n})}\n(d, d_k) each`}
						</Box>
					)}
					<Arr p={[i ? 366 : 380, h.y, 412, h.y]} c={h.c} on={s >= 2} flow={s === 2} />
					<G o={s >= 2} d={0.3}>
						<T x={465} y={h.y - 53} c="muted" size={12.5}>
							{'attention map (N, N)'}
						</T>
						<Cells x={422} y={h.y - 42} rows={5} cols={5} cw={17} c={h.c} v={(a, b) => h.map[a][b]} />
					</G>
					<Arr p={[514, h.y, 556, h.y]} c={h.c} on={s >= 3} flow={s === 3} />
					<G o={s >= 3} d={0.3}>
						<Box x={582} y={h.y} w={38} h={84} c={h.c} />
						<T x={582} y={h.y + 55} c="muted" size={13} math>
							{'(N, d_v)'}
						</T>
					</G>
					<Arr p={[606, h.y, 662, 235 + (i - 1) * 34]} c={h.c} on={s >= 4} flow={s === 4} />
					<G o={s >= 4} d={0.4 + i * 0.25}>
						<Box x={690 + i * 38} y={235} w={38} h={84} c={h.c} />
					</G>
				</g>
			))}
			{['W_Q', 'W_K', 'W_V'].map((n, k) => (
				<g key={n}>
					<T x={186 + k * 76} y={42} math>
						{n}
					</T>
					<Cells x={154 + k * 76} y={56} rows={1} cols={8} cw={8} ch={72} c="grey" cc={(_, j) => (j < 2 ? 'blue' : 'grey')} v={(_, j) => (j < 2 ? 70 : 22)} o={(_, j) => (j < 2 || s !== 1 ? 1 : 0.45)} />
					<Box x={162 + k * 76} y={92} w={19} h={78} c="blue" fill="none" hot={s === 1} />
				</g>
			))}
			<T x={262} y={145} c="muted" size={12.5}>
				{'each W is (d, d); head 1 uses only its blue columns'}
			</T>
			<T x={262} y={305} c="muted" size={20}>
				⋮
			</T>
			<G o={s >= 4} d={0.4}>
				<T x={728} y={178}>
					Concat
				</T>
				<T x={728} y={291} c="muted" size={13} math>
					{'(N, h d_v) = (N, d)'}
				</T>
			</G>
			<Arr p={[788, 235, 810, 235]} on={s >= 5} />
			<G o={s >= 5} d={0.3}>
				<Box x={842} y={235} w={58} h={54} c="green" math>
					{'W_O\n(d, d)'}
				</Box>
			</G>
			<Arr p={[873, 235, 890, 235]} on={s >= 5} d={0.5} />
			<G o={s >= 5} d={0.8}>
				<Box x={923} y={235} w={62} h={54} size={14}>
					{'output\n(N, d)'}
				</Box>
			</G>
		</>
	),
};

/* 3 ── Concat × W_O is a sum of the heads' writes ────────────────────────── */
const HC: Hue[] = ['blue', 'orange', 'violet'];
const sumOfHeads: Scene = {
	w: 920,
	h: 300,
	dur: 3.2,
	caps: [
		'Concatenating and multiplying by $W_O$: head $r$’s columns only ever meet the block $W_O^{(r)}$',
		"$H_1\\, W_O^{(1)}$: head 1's write, $(N, d)$",
		"$+\\ H_2\\, W_O^{(2)}$: head 2's write, $(N, d)$",
		"$+\\ H_3\\, W_O^{(3)}$: head 3's write, $(N, d)$",
		'$\\text{Concat}(H_1, \\dots, H_h)\\,W_O = \\sum_{r=1}^{h} H_r\\, W_O^{(r)}$: the same as adding up the heads. Each head has its own value path $M_{OV}^{(r)} = W_V^{(r)} W_O^{(r)}$',
	],
	draw: (s) => (
		<>
			{HC.map((c, i) => {
				const dim = s >= 1 && s <= 3 && s !== i + 1 ? 0.35 : 1;
				const x = 368 + i * 188;
				return (
					<g key={c}>
						<G o={dim}>
							<Box x={36 + i * 36} y={130} w={36} h={150} c={c} math hot={s === i + 1}>
								{`H_${i + 1}`}
							</Box>
							<Box x={226} y={80 + i * 50} w={112} h={50} c={c} math hot={s === i + 1}>
								{`W_O^{(${i + 1})}`}
							</Box>
						</G>
						<G o={s >= i + 1}>
							<T x={x - 28} y={130} size={24}>
								{i ? '+' : '='}
							</T>
							<Box x={x + 10} y={130} w={36} h={150} c={c} math>
								{`H_${i + 1}`}
							</Box>
							<Box x={x + 86} y={130} w={104} h={50} c={c} math>
								{`W_O^{(${i + 1})}`}
							</Box>
							<T x={x + 86} y={192} c={c} size={14}>
								{`head ${i + 1}'s write\n(N, d)`}
							</T>
						</G>
					</g>
				);
			})}
			<T x={148} y={130} size={24}>
				×
			</T>
			<T x={72} y={222} c="muted" size={13} math>
				{'(N, h d_v)'}
			</T>
			<T x={226} y={222} c="muted" size={13} math>
				{'W_O  (h d_v, d)'}
			</T>
			<G o={s >= 4}>
				<T x={460} y={272} math size={18}>
					{'Concat(H_1, …, H_h) W_O = Σ_r H_r W_O^{(r)}'}
				</T>
			</G>
		</>
	),
};

const scenes = { averaging, architecture, sumOfHeads };

export default function Lesson2({ scene, ...rest }: FigureProps & { scene: keyof typeof scenes }) {
	return <FigurePlayer scene={scenes[scene]} {...rest} />;
}
