/** Animations for the MLA half of "Shrinking the KV Cache". Tall figures show one panel at a time. */
import type { ReactNode } from 'react';
import { Arr, Bar, G, Mat, Panel, T, type Hue, type Scene } from './kit';

const HC: Hue[] = ['blue', 'orange', 'green', 'violet'];
const Title = ({ children, y = 18, c }: { children: string; y?: number; c?: Hue }) => (
	<T x={12} y={y} a="start" b size={17} c={c}>
		{children}
	</T>
);
const Op = ({ x, y, children }: { x: number; y: number; children: string }) => (
	<T x={x} y={y} size={20}>
		{children}
	</T>
);
/** One panel of a tall figure; only the current one is visible. */
const Page = ({ on, children }: { on: boolean; children: ReactNode }) => <G o={on}>{children}</G>;

/* 1 ── from GQA to MLA, matrix by matrix ─────────────────────────────────── */
const DARK = [2, 6];
const UK = [
	[['0.9', '0.6'], ['0.1', '0.7'], ['-2.8', '1.0'], ['-1.0', '-1.7']],
	[['0.3', '0.7'], ['-0.4', '-1.1'], ['0.0', '-0.1'], ['1.4', '0.7']],
	[['0.2', '1.1'], ['-0.2', '-0.9'], ['0.6', '0.6'], ['-0.2', '-0.8']],
	[['0.2', '-2.5'], ['0.7', '0.5'], ['-1.6', '0.1'], ['-1.0', '0.8']],
];
const gqaToMla: Scene = {
	w: 1040,
	h: 370,
	dur: 4,
	caps: [
		'**1.** GQA score for head $i$ (group $g$): $x_m\\, W_Q^{(i)}\\, W_K^{(g)\\top}\\, x_j^\\top$',
		'**1.** Only the middle $d \\times d$ product matters: $M_i = W_Q^{(i)} W_K^{(g)\\top}$, rank $\\le d_k$',
		'**1.** Where the brackets go decides what is cached: the part that depends only on token $j$',
		'**2.** GQA rewritten: cache one vector $c_j = x_j\\,[W_K^{(1)} | W_K^{(2)}]$ ($G = 2$, $d_k = 2$)',
		"**2.** Heads 1, 2 use group 1's selector $S_1$: same selector, same slice, identical keys",
		'**2.** Heads 3, 4 use group 2\'s $S_2$. That is all "sharing" means',
		'**3.** MLA: $c_j = x_j\\, W_{DKV}$, still one cached vector, now from a learned matrix',
		'**3.** Replace the fixed selectors by a learned matrix $W_{UK}^{(i)}$ per head (same cache, same shapes): each head reads its own learned mix of all of $c_j$, so it gets its own key',
		"**3.** GQA is the special case where $W_{UK}^{(i)}$ is its group's selector $S_g$. Values work the same way: $v_{i,j} = c_j W_{UV}^{(i)}$",
	],
	draw: (s) => {
		const p = s < 3 ? 0 : s < 6 ? 1 : 2;
		const heads = (mla: boolean) =>
			[0, 1, 2, 3].map((h) => {
				const x = 462 + h * 156;
				const g = h < 2 ? 0 : 1;
				const c: Hue = mla ? HC[h] : g ? 'green' : 'blue';
				const on = mla ? s >= 7 : s >= 4 + g;
				return (
					<G key={h} o={on} d={(mla ? h : h % 2) * 0.4}>
						<Op x={x - 46} y={170}>
							×
						</Op>
						<Mat x={x} y={170} rows={4} cols={2} cw={mla ? 27 : 22} ch={24} c={c} size={mla ? 11.5 : 14} label={mla ? `W_{UK}^{(${h + 1})}` : `S_${g + 1} (head ${h + 1})`} sub={mla ? 'd_c × d_k' : 'Gd_k × d_k'} t={(i, j) => (mla ? UK[h][i][j].replace('-', '−') : i === g * 2 + j ? '1' : '0')} v={(i, j) => (mla ? 10 + Math.abs(Number(UK[h][i][j])) * 18 : i === g * 2 + j ? 55 : 2)} />
						<T x={x + 41} y={170} size={18}>
							=
						</T>
						<Mat x={x + 69} y={170} rows={1} cols={2} cw={14} ch={20} c={c} label={`k_{${h + 1},j}`} v={() => 40} />
					</G>
				);
			});
		return (
			<>
				<Page on={p === 0}>
					<Title>{'1. GQA score for head i (group g): only the middle d × d product matters'}</Title>
					<Mat x={82} y={160} rows={1} cols={8} cw={17} c="orange" label="x_m" sub="1 × d" />
					<Mat x={196} y={160} rows={8} cols={2} cw={18} c="orange" v={() => 38} label="W_Q^{(i)}" sub="d × d_k" />
					<Mat x={308} y={160} rows={2} cols={8} cw={18} c="blue" v={() => 42} label="W_K^{(g)⊤}" sub="d_k × d" />
					<Mat x={418} y={160} rows={8} cols={1} cw={18} c="blue" label="x_j^⊤" sub="d × 1" />
					<G o={s >= 1}>
						<Op x={456} y={160}>
							=
						</Op>
						<Mat x={548} y={160} rows={1} cols={8} cw={17} c="orange" label="x_m" sub="1 × d" />
						<Mat x={712} y={160} rows={8} cols={8} cw={18} c="violet" label="M_i = W_Q^{(i)}W_K^{(g)⊤}" sub="d × d, rank ≤ d_k" v={(i, j) => (DARK.includes(j) && i !== 1 && i !== 5 ? 60 : 14 + ((i * 3 + j * 5) % 4) * 6)} hot={s === 1} />
						<Mat x={818} y={160} rows={8} cols={1} cw={18} c="blue" label="x_j^⊤" sub="d × 1" />
					</G>
					<G o={s >= 2}>
						<T x={30} y={300} a="start" math size={17}>
							{'[x_mW_Q^{(i)}] · [x_jW_K^{(g)}]^⊤'}
						</T>
						<T x={270} y={300} a="start" size={15}>
							{'→ cache x_jW_K^{(g)}: d_k numbers per group (GQA)'}
						</T>
						<T x={30} y={338} a="start" math size={17}>
							{'[x_mM_i] · [x_j]^⊤'}
						</T>
						<T x={270} y={338} a="start" size={15}>
							{'→ cache x_j itself: d numbers, every head keeps its full M_i, but each score costs d'}
						</T>
					</G>
				</Page>
				<Page on={p === 1}>
					<Title>{'2. GQA rewritten: cache one vector c_j, and each head cuts out a fixed slice of it (G = 2, d_k = 2)'}</Title>
					<Mat x={78} y={170} rows={1} cols={8} cw={17} c="blue" label="x_j" sub="1 × d" />
					<Mat x={204} y={170} rows={8} cols={4} cw={18} frame="grey" cc={(_, j) => (j < 2 ? 'blue' : 'green')} v={() => 42} label="[W_K^{(1)}|W_K^{(2)}]" sub="d × Gd_k" />
					<Op x={262} y={170}>
						=
					</Op>
					<Mat x={326} y={170} rows={1} cols={4} cw={22} frame="blue" cc={(_, j) => (j < 2 ? 'blue' : 'green')} v={() => 40} label="c_j (cached)" sub="1 × Gd_k" hot={s === 3} />
					{heads(false)}
					<G o={s >= 5}>
						<T x={690} y={320} c="red">
							{'heads 1, 2 use group 1\'s selector S_1; heads 3, 4 use group 2\'s S_2.\nSame selector, same slice: identical keys. That is all "sharing" means.'}
						</T>
					</G>
				</Page>
				<Page on={p === 2}>
					<Title>{'3. MLA: replace the fixed selectors by a learned matrix W_{UK}^{(i)} per head (same cache, same shapes)'}</Title>
					<Mat x={78} y={170} rows={1} cols={8} cw={17} c="blue" label="x_j" sub="1 × d" />
					<Mat x={204} y={170} rows={8} cols={4} cw={18} c="tan" label="W_{DKV}" sub="d × d_c (learned)" hot={s === 6} />
					<Op x={262} y={170}>
						=
					</Op>
					<Mat x={326} y={170} rows={1} cols={4} cw={22} c="blue" v={() => 40} label="c_j (cached)" sub="1 × d_c" hot={s === 6} />
					{heads(true)}
					<G o={s >= 8}>
						<T x={676} y={320} c="green" size={14}>
							{"each head reads its own learned mix of all of c_j, so it gets its own key.\nGQA is the special case where W_{UK}^{(i)} is its group's selector S_g. Values work the same way: v_{i,j} = c_jW_{UV}^{(i)}."}
						</T>
					</G>
				</Page>
			</>
		);
	},
};

/* 2 ── plain query vs compressed query ───────────────────────────────────── */
const headCol = (_: number, j: number) => HC[Math.floor(j / 2)];
const queryCompression: Scene = {
	w: 988,
	h: 610,
	dur: 3.6,
	caps: [
		'**Plain query (MHA):** every head reads $x$ directly. $q = x\\,W_Q$ is one multiplication; $W_Q$ has one column block per head',
		"Cut: each slice = one head's query (128 numbers)",
		"Head $i$'s query reads $x$ through its own columns, any directions in all $d = 5120$ numbers of $x$. Each column block is updated only by its own head",
		'**Compressed query (MLA):** $c^Q = x\\,W_{DQ}$, the query down-projection, shared by all heads. $c^Q$ is not cached',
		'$q = c^Q W_{UQ}$, again one column block per head; same slicing as MHA',
		"Every head's query is a mix of the same $d_c' = 1536$ numbers; what $W_{DQ}$ leaves out, no head can see. All heads update the one shared $W_{DQ}$ together",
	],
	draw: (s) => {
		const slices = (x: number, y: number, on: boolean) =>
			[0, 1, 2, 3].map((h) => (
				<G key={h} o={on} d={h * 0.2}>
					<Mat x={x + h * 50} y={y} rows={1} cols={2} cw={15} ch={20} c={HC[h]} v={() => 45} label={`q_${h + 1}`} sub="1 × d_k" />
				</G>
			));
		return (
			<>
				<Title>Plain query (MHA): every head reads x directly</Title>
				<Mat x={76} y={140} rows={1} cols={8} cw={15} ch={20} c="grey" label="x" sub="1 × d (5120)" />
				<Arr p={[144, 140, 206, 140]} flow={s === 0} />
				<Op x={175} y={122}>
					×
				</Op>
				<Mat x={276} y={140} rows={8} cols={8} cw={16} frame="tan" cc={headCol} v={() => 32} label="W_Q = [W_Q^{(1)}|W_Q^{(2)}|W_Q^{(3)}|W_Q^{(4)}]" ls={14} sub={'d × hd_k (5120 × 16384)\none column block per head'} hot={s === 0 || s === 2} />
				<Arr p={[348, 140, 424, 140]} flow={s === 0} />
				<Op x={386} y={122}>
					=
				</Op>
				<Mat x={492} y={140} rows={1} cols={8} cw={15} ch={20} frame="grey" cc={headCol} v={() => 45} label="q = x W_Q" sub="1 × hd_k (16384)" />
				<Arr p={[562, 140, 628, 140]} on={s >= 1} flow={s === 1} />
				<G o={s >= 1}>
					<T x={594} y={122} b size={14} c="muted">
						cut
					</T>
					<T x={730} y={198} c="muted" size={13}>
						{"each slice = one head's query (128 numbers)"}
					</T>
				</G>
				{slices(655, 140, s >= 1)}
				<G o={s >= 2}>
					<T x={620} y={236} size={13.5}>
						{"head i's query reads x through its own columns, any directions in all d = 5120\nnumbers of x; each column block is updated only by its own head"}
					</T>
				</G>
				<line x1={12} y1={284} x2={948} y2={284} stroke="var(--fn-border)" />
				<G o={s >= 3 ? 1 : 0.12}>
					<Title y={308}>{'Compressed query (MLA): every head reads only the shared c^Q'}</Title>
					<Mat x={76} y={440} rows={1} cols={8} cw={15} ch={20} c="grey" label="x" sub="1 × d (5120)" />
				</G>
				<Arr p={[144, 440, 196, 440]} on={s >= 3} flow={s === 3} />
				<G o={s >= 3} d={0.3}>
					<Op x={170} y={422}>
						×
					</Op>
					<Mat x={228} y={440} rows={8} cols={3} cw={16} c="tan" label="W_{DQ}" sub={"query down-proj\nd × d_c' (5120 × 1536)\nshared by all heads"} hot={s === 3 || s === 5} />
				</G>
				<Arr p={[260, 440, 318, 440]} on={s >= 3} d={0.6} />
				<G o={s >= 3} d={0.9}>
					<Op x={288} y={422}>
						=
					</Op>
					<Mat x={350} y={440} rows={1} cols={3} cw={16} ch={20} c="orange" v={() => 50} label="c^Q" sub={"1 × d_c' (1536)\nnot cached"} hot={s === 5} />
				</G>
				<Arr p={[382, 440, 428, 440]} on={s >= 4} flow={s === 4} />
				<G o={s >= 4} d={0.3}>
					<Op x={404} y={422}>
						×
					</Op>
					<Mat x={500} y={440} rows={3} cols={8} cw={16} frame="tan" cc={headCol} v={() => 32} label="W_{UQ} = [W_{UQ}^{(1)}|…|W_{UQ}^{(4)}]" ls={14} sub={"query up-proj\nd_c' × hd_k (1536 × 16384)\none column block per head"} />
				</G>
				<Arr p={[570, 440, 612, 440]} on={s >= 4} d={0.6} />
				<G o={s >= 4} d={0.9}>
					<Op x={590} y={422}>
						=
					</Op>
					<Mat x={682} y={440} rows={1} cols={8} cw={15} ch={20} frame="grey" cc={headCol} v={() => 45} label="q = c^QW_{UQ}" sub="1 × hd_k (16384)" />
				</G>
				<Arr p={[750, 440, 778, 440]} on={s >= 4} d={1.1} />
				{slices(798, 440, s >= 4)}
				<G o={s >= 4} d={1.1}>
					<T x={873} y={494} c="muted" size={13}>
						{'same slicing as MHA:\nhead i = column block i'}
					</T>
				</G>
				<G o={s >= 5}>
					<T x={494} y={582} size={13.5}>
						{"every head's query is a mix of the same d_c' = 1536 numbers; what W_{DQ} leaves out, no head can see.\nAll heads update the one shared W_{DQ} together."}
					</T>
				</G>
			</>
		);
	},
};

/* 3 ── rebuild vs absorb ─────────────────────────────────────────────────── */
const cRows = (x: number, y: number, ch: number) =>
	[1, 2, 3, 4, 5].map((j) => (
		<T key={j} x={x} y={y + (j - 3) * ch} math size={14} a="end">
			{`c_${j}`}
		</T>
	));
const absorb: Scene = {
	w: 960,
	h: 430,
	dur: 3.8,
	caps: [
		'**A. Rebuild:** turn every cached latent back into a key and a value. $K_i = C\\,W_{UK}^{(i)},\\ V_i = C\\,W_{UV}^{(i)}$',
		'**A.** Then attend: $s_i = q_i K_i^\\top$, softmax gives $a_i$, and $o_i = a_i V_i$',
		'**A.** Built at EVERY step, for all $T$ tokens and all heads, then thrown away: ≈ 275G operations at $T = 8192$, the recomputation the KV cache was invented to avoid',
		'**B. Absorb:** move $W_{UK}^{(i)}$ onto the query. $\\tilde q_i = q_i W_{UK}^{(i)\\top}$, once per step',
		'**B.** Attend on $C$ itself: $s_i = \\tilde q_i C^\\top$ reads $C$ as is',
		'**B.** Mix the cached latents: $z_i = a_i C$ reads $C$ again',
		'**B.** $W_{UV}^{(i)}$ after the sum: $o_i = z_i W_{UV}^{(i)}$, then $W_O$. Total ≈ 2.2G operations, no key or value built, same result as A',
	],
	draw: (s) => {
		const b = s >= 3;
		return (
			<>
				<Page on={!b}>
					<Title>A. Rebuild: turn every cached latent back into a key and a value, then attend</Title>
					<Mat x={82} y={210} rows={5} cols={4} cw={19} ch={21} c="blue" v={() => 40} label="C (cache)" sub="T × d_c" />
					{cRows(34, 210, 21)}
					{[
						{ y: 130, w: 'W_{UK}^{(i)}', k: 'K_i' },
						{ y: 306, w: 'W_{UV}^{(i)}', k: 'V_i' },
					].map((r) => (
						<g key={r.k}>
							<Arr p={[128, 210, 188, r.y]} flow={s === 0} />
							<Mat x={218} y={r.y} rows={4} cols={2} cw={20} ch={18} c="tan" label={r.w} sub="d_c × d_k" />
							<Arr p={[246, r.y, 306, r.y]} />
							<Op x={276} y={r.y - 16}>
								=
							</Op>
							<Mat x={336} y={r.y} rows={5} cols={2} cw={20} ch={20} c="red" label={r.k} sub="T × d_k" hot={s === 2} />
						</g>
					))}
					<G o={s >= 1}>
						<Mat x={470} y={74} rows={1} cols={2} cw={20} ch={20} c="orange" label="q_i" />
					</G>
					<Arr p={[496, 76, 540, 114]} bend={8} c="orange" on={s >= 1} />
					<Arr p={[364, 130, 494, 130]} c="red" on={s >= 1} flow={s === 1} />
					<G o={s >= 1} d={0.4}>
						<Mat x={552} y={130} rows={1} cols={5} cw={20} ch={20} c="red" sub={'s_i = q_iK_i^⊤\n1 × T'} />
					</G>
					<Arr p={[610, 130, 654, 130]} on={s >= 1} d={0.7} />
					<G o={s >= 1} d={0.9}>
						<Mat x={712} y={130} rows={1} cols={5} cw={20} ch={20} c="red" label="a_i" sub="softmax" />
					</G>
					<Arr p={[770, 138, 832, 222]} bend={10} on={s >= 1} d={1.2} />
					<Arr p={[364, 310, 812, 244]} bend={-24} c="red" on={s >= 1} d={1.2} />
					<G o={s >= 1} d={1.6}>
						<Mat x={842} y={240} rows={1} cols={2} cw={20} ch={20} c="green" v={() => 45} sub={'o_i = a_iV_i\n1 × d_k'} />
					</G>
					<G o={s >= 2}>
						<T x={400} y={396} c="red" b size={15}>
							built at EVERY step, for all T tokens and all heads, then thrown away
						</T>
						<T x={620} y={340} size={14} a="start">
							{'cost per step (all 128 heads, T = 8192):\nrebuild K, V ≈ 275G operations\nattention itself: 0.54G operations'}
						</T>
					</G>
				</Page>
				<Page on={b}>
					<Title>{'B. Absorb: move W_{UK}^{(i)} onto the query and W_{UV}^{(i)} after the sum; attend on C itself'}</Title>
					<Mat x={48} y={104} rows={1} cols={2} cw={20} ch={20} c="orange" label="q_i" sub="1 × d_k" />
					<Arr p={[76, 104, 116, 104]} flow={s === 3} />
					<Op x={96} y={86}>
						×
					</Op>
					<Mat x={164} y={104} rows={2} cols={4} cw={20} ch={18} c="tan" label="W_{UK}^{(i)⊤}" sub="d_k × d_c" hot={s === 3} />
					<Arr p={[212, 104, 256, 104]} />
					<Op x={234} y={86}>
						=
					</Op>
					<Mat x={304} y={104} rows={1} cols={4} cw={20} ch={20} c="orange" v={() => 45} label="q̃_i" sub="1 × d_c, once per step" />
					<Mat x={350} y={280} rows={5} cols={4} cw={19} ch={21} c="blue" v={() => 40} label="C (cache)" sub="T × d_c, read as is" hot={s === 4 || s === 5} />
					{cRows(302, 280, 21)}
					<Arr p={[352, 104, 486, 104]} c="orange" on={s >= 4} flow={s === 4} />
					<Arr p={[396, 264, 540, 150]} bend={-20} c="blue" on={s >= 4} flow={s === 4} />
					<G o={s >= 4} d={0.4}>
						<T x={436} y={200} c="blue" b size={14}>
							read
						</T>
						<Mat x={544} y={104} rows={1} cols={5} cw={20} ch={20} c="red" label="s_i = q̃_iC^⊤" sub="1 × T" />
					</G>
					<Arr p={[602, 104, 646, 104]} on={s >= 4} d={0.8} />
					<G o={s >= 4} d={1}>
						<Mat x={704} y={104} rows={1} cols={5} cw={20} ch={20} c="red" label="a_i" sub="softmax" />
					</G>
					<Arr p={[704, 142, 630, 236]} on={s >= 5} flow={s === 5} />
					<Arr p={[396, 300, 566, 280]} bend={-18} c="blue" on={s >= 5} flow={s === 5} />
					<G o={s >= 5} d={0.4}>
						<T x={480} y={328} c="blue" b size={14}>
							read again
						</T>
						<Mat x={616} y={276} rows={1} cols={4} cw={20} ch={20} c="blue" v={() => 45} label="z_i = a_iC" sub={'1 × d_c:\nmix of latents'} />
					</G>
					<Arr p={[664, 276, 706, 276]} on={s >= 6} flow={s === 6} />
					<G o={s >= 6} d={0.3}>
						<Op x={684} y={258}>
							×
						</Op>
						<Mat x={738} y={276} rows={4} cols={2} cw={20} ch={18} c="tan" label="W_{UV}^{(i)}" sub="d_c × d_k" />
						<Op x={788} y={258}>
							=
						</Op>
					</G>
					<Arr p={[766, 276, 808, 276]} on={s >= 6} d={0.6} />
					<G o={s >= 6} d={0.9}>
						<Mat x={836} y={276} rows={1} cols={2} cw={20} ch={20} c="green" v={() => 45} label="o_i" sub="1 × d_k" />
						<T x={874} y={276} a="start" math>
							{'→ W_O'}
						</T>
						<T x={480} y={398} size={14}>
							{'cost per step (all 128 heads, T = 8192): q̃_i 16.8M + scores and mix 2.15G + z_iW_{UV}^{(i)} 16.8M\ntotal ≈ 2.2G operations, no key or value built'}
						</T>
					</G>
				</Page>
			</>
		);
	},
};

/* 4 ── RoPE breaks absorption; decoupled RoPE ────────────────────────────── */
const ROT: Record<number, string[][]> = {
	3: [['0', '−1'], ['1', '0']],
	2: [['−1', '0'], ['0', '−1']],
	1: [['0', '1'], ['−1', '0']],
};
const decoupledRope: Scene = {
	w: 980,
	h: 500,
	dur: 3.8,
	caps: [
		'**1. RoPE on the whole key.** Rotating $q_i$ by $t$ and $k_{i,j}$ by $j$ leaves $R_{t-j}$ in the middle: $s_{ij} = q_i\\,R_{t-j}\\,W_{UK}^{(i)\\top} c_j^\\top$. Cached token $j = 1$ needs $R_3$',
		'**1.** Cached token $j = 2$ needs $R_2$: a different query',
		'**1.** Cached token $j = 3$ needs $R_1$: different again',
		'**1.** The middle matrix changes with $j$, so there is no single $\\tilde q_i$: one per cached token, for every head. ≈ 137G operations per step at $T = 8192$',
		'**2. Decoupled RoPE.** Content part with no rotation, absorbed as before: $\\tilde q_i = q^C_i W_{UK}^{(i)\\top}$',
		'**2.** Position query: $c^Q$ times the new trainable $W_{QR}^{(i)}$, then $\\text{RoPE}_t$, gives $q^R_i$ (own per head, 64)',
		'**2.** Position key: $x_j$ times the new trainable $W_{KR}$ (one, shared by all heads), then $\\text{RoPE}_j$, gives $k^R_j$: rotated once, at its own position $j$, then cached',
		'**2.** One dot product of 576 numbers: $s_i = [\\tilde q_i | q^R_i]\\,[C | K^R]^\\top / \\sqrt{192}$ = content (absorbed) + position (64 wide)',
		'**2.** $z_i = a_i C$ reads $C$ only: values carry no position. Then $W_{UV}^{(i)}$ gives $o_i$. Cache per token per layer: 512 + 64 = 576 (MHA: 32,768)',
	],
	draw: (s) => {
		const b = s >= 4;
		return (
			<>
				<Page on={!b}>
					<Title>{'1. RoPE on the whole key: a rotation lands between q_i and W_{UK}^{(i)⊤}, different for every cached token'}</Title>
					<T x={12} y={44} a="start" c="muted" size={13}>
						newest token at position t = 4; rotation 90° per position (toy sizes)
					</T>
					{[1, 2, 3].map((j) => {
						const y = 108 + (j - 1) * 106;
						return (
							<G key={j} o={s >= j - 1}>
								<T x={12} y={y} a="start">
									{`cached token j = ${j}:`}
								</T>
								<Mat x={198} y={y} rows={1} cols={2} cw={20} ch={20} c="orange" label={j === 1 ? 'q_i' : undefined} />
								<Op x={240} y={y}>
									×
								</Op>
								<Mat x={292} y={y} rows={2} cols={2} cw={26} ch={25} c="violet" label={`R_{t−${j}} = R_${4 - j}`} t={(r, k) => ROT[4 - j][r][k]} hot={s === j - 1 || s === 3} size={14} />
								<Op x={344} y={y}>
									×
								</Op>
								<Mat x={406} y={y} rows={2} cols={4} cw={20} ch={19} c="tan" label={j === 1 ? 'W_{UK}^{(i)⊤}' : undefined} />
								<Op x={470} y={y}>
									=
								</Op>
								<Mat x={536} y={y} rows={1} cols={4} cw={20} ch={20} c="orange" v={(_, k) => 18 + ((k * 7 + j * 11) % 5) * 11} label={`query for j = ${j}`} ls={13} hot={s === 3} />
								<Op x={594} y={y}>
									·
								</Op>
								<Mat x={652} y={y} rows={1} cols={4} cw={20} ch={20} c="blue" v={() => 40} label={`c_${j} (cache)`} ls={13} />
								<Op x={712} y={y}>
									=
								</Op>
								<T x={742} y={y} math size={17}>
									{`s_{i${j}}`}
								</T>
							</G>
						);
					})}
					<T x={870} y={150} math size={16}>
						{'s_{ij} =\nq_i R_{t−j}W_{UK}^{(i)⊤}c_j^⊤'}
					</T>
					<G o={s >= 3}>
						<T x={480} y={420} c="red" size={15}>
							{'The middle matrix changes with j, so there is no single q̃_i: one per cached token, for every head.\nCost: 16.8M operations per cached token, ≈ 137G per step at T = 8192\n(values carry no rotation, so W_{UV} is still absorbed).'}
						</T>
					</G>
				</Page>
				<Page on={b}>
					<Title>2. Decoupled RoPE: content part with no rotation (absorbed as before) + a small rotated part</Title>
					<Mat x={48} y={90} rows={1} cols={2} cw={20} ch={20} c="orange" label="q_i^C" sub="content, 1 × d_k" />
					<Op x={92} y={90}>
						×
					</Op>
					<Mat x={150} y={90} rows={2} cols={4} cw={20} ch={18} c="tan" label="W_{UK}^{(i)⊤}" sub="d_k × d_c" />
					<Op x={210} y={90}>
						=
					</Op>
					<Mat x={270} y={90} rows={1} cols={4} cw={20} ch={20} c="orange" v={() => 45} label="q̃_i" sub="1 × d_c (512)" hot={s === 4} />
					<G o={s >= 5}>
						<Mat x={48} y={222} rows={1} cols={3} cw={18} ch={20} c="orange" label="c^Q" sub="1 × 1536" />
						<Op x={92} y={222}>
							×
						</Op>
						<Mat x={132} y={222} rows={3} cols={2} cw={18} ch={18} c="tan" label="W_{QR}^{(i)}" hot={s === 5} />
						<T x={128} y={278} c="tan" size={12} b>
							{'NEW, trainable\n1536 × 64 per head'}
						</T>
						<T x={198} y={206} c="violet" b size={14}>
							{'RoPE_t'}
						</T>
						<Mat x={264} y={222} rows={1} cols={2} cw={20} ch={20} c="violet" v={() => 45} label="q_i^R" sub="own per head, 1 × 64" />
					</G>
					<Arr p={[156, 222, 238, 222]} c="violet" on={s >= 5} flow={s === 5} />
					<G o={s >= 6}>
						<Mat x={58} y={394} rows={1} cols={6} cw={15} ch={20} c="grey" label="x_j" sub="1 × 5120" />
						<Op x={118} y={394}>
							×
						</Op>
						<Mat x={156} y={394} rows={6} cols={2} cw={18} ch={16} c="tan" label="W_{KR}" hot={s === 6} />
						<T x={150} y={470} c="tan" size={12} b>
							{'NEW, trainable\n5120 × 64, ONE shared by all heads'}
						</T>
						<T x={214} y={378} c="violet" b size={14}>
							{'RoPE_j'}
						</T>
						<Mat x={278} y={394} rows={1} cols={2} cw={20} ch={20} c="violet" v={() => 45} label="k_j^R" sub="1 × 64" />
					</G>
					<Arr p={[180, 394, 250, 394]} c="violet" on={s >= 6} flow={s === 6} />
					<Arr p={[304, 400, 490, 418]} bend={-26} c="violet" on={s >= 6} d={0.5} />
					<G o={s >= 6} d={0.6}>
						<T x={372} y={464} c="violet" b size={14}>
							store
						</T>
					</G>
					<Mat x={440} y={352} rows={5} cols={4} cw={19} ch={21} c="blue" v={() => 40} label="[C | K^R] cache" ls={14} />
					{cRows(392, 352, 21)}
					<G o={s >= 6 ? 1 : 0.2}>
						<Mat x={504} y={352} rows={5} cols={2} cw={19} ch={21} c="violet" v={() => 45} />
						<T x={536} y={352} a="start" c="violet" size={12.5}>
							{'k_j^R rotated once,\nat its own position j,\nthen cached;\none for all heads'}
						</T>
					</G>
					<Arr p={[316, 90, 390, 116]} c="orange" on={s >= 7} flow={s === 7} />
					<Arr p={[290, 218, 484, 138]} bend={-18} c="violet" on={s >= 7} flow={s === 7} />
					<G o={s >= 7} d={0.4}>
						<Mat x={436} y={120} rows={1} cols={4} cw={20} ch={20} c="orange" v={() => 45} label="[q̃_i | q_i^R]" ls={14} sub="1 × 576" />
						<Mat x={500} y={120} rows={1} cols={2} cw={20} ch={20} c="violet" v={() => 45} />
					</G>
					<Arr p={[526, 120, 580, 120]} on={s >= 7} d={0.7} />
					<Arr p={[532, 300, 630, 164]} bend={-18} c="blue" on={s >= 7} d={0.7} flow={s === 7} />
					<G o={s >= 7} d={0.9}>
						<T x={546} y={214} c="blue" b size={14}>
							read 576
						</T>
						<Mat x={636} y={120} rows={1} cols={5} cw={20} ch={20} c="red" sub="1 × T" />
						<T x={650} y={86} math size={14}>
							{'s_i = [q̃_i|q_i^R][C|K^R]^⊤/√192'}
						</T>
					</G>
					<Arr p={[692, 120, 738, 120]} on={s >= 7} d={1.1} />
					<G o={s >= 7} d={1.3}>
						<Mat x={796} y={120} rows={1} cols={5} cw={20} ch={20} c="red" label="a_i" sub="softmax" />
						<T x={870} y={194} size={13} a="middle">
							{'one dot product of 576 =\nq̃_i · c_j (content, absorbed)\n+ q_i^R · k_j^R (position, 64 wide)'}
						</T>
					</G>
					<Arr p={[776, 158, 732, 348]} on={s >= 8} flow={s === 8} />
					<Arr p={[430, 412, 670, 398]} bend={-34} c="blue" on={s >= 8} flow={s === 8} />
					<G o={s >= 8} d={0.4}>
						<T x={590} y={476} c="blue" size={13}>
							{'read C only: values carry no position'}
						</T>
						<Mat x={722} y={388} rows={1} cols={4} cw={20} ch={20} c="blue" v={() => 45} label="z_i = a_iC" sub="1 × 512" />
						<Op x={784} y={388}>
							×
						</Op>
						<Mat x={828} y={388} rows={4} cols={2} cw={20} ch={18} c="tan" label="W_{UV}^{(i)}" sub="d_c × d_k" />
						<Op x={872} y={388}>
							=
						</Op>
						<Mat x={914} y={388} rows={1} cols={2} cw={20} ch={20} c="green" v={() => 45} label="o_i" sub="1 × d_k" />
						<T x={850} y={290} c="blue" size={13}>
							{'cache per token per layer:\n512 + 64 = 576 (MHA: 32,768)'}
						</T>
					</G>
				</Page>
			</>
		);
	},
};

/* 5 ── the whole MLA layer ───────────────────────────────────────────────── */
const mlaLayer: Scene = {
	w: 1100,
	h: 560,
	dur: 4,
	caps: [
		'**Prefill:** all prompt tokens at once. Three down-projections: $c^Q = XW_{DQ}$, $C = XW_{DKV}$, $K^R = \\text{RoPE}(XW_{KR})$',
		'Prefill: $C$ and $K^R$ are stored in the KV cache of this layer',
		'Prefill: query up-projections (per head): $Q^C_i = c^Q W_{UQ}^{(i)}$ and $Q^R_i = \\text{RoPE}(c^Q W_{QR}^{(i)})$',
		'Prefill: $K^C_i = C\\,W_{UK}^{(i)},\\ V_i = C\\,W_{UV}^{(i)}$, built once for the prompt, used, then dropped (compute-bound, so the extra math is fine)',
		'Prefill: $S_i = (Q^C_i K^{C\\top}_i + Q^R_i K^{R\\top})/\\sqrt{d_k + d_R}$ (content + position), causal mask, softmax, times $V_i$ gives $O_i$; concat, times $W_O$, gives $Y$',
		'**Decode:** one new token goes through the same three down-projections; $c_t$ and $k^R_t$ are appended to the cache as a new row',
		'Decode: $q^C_i$ and $q^R_i$; the key up-projection moves onto the query (absorb): $\\tilde q_i = q^C_i W_{UK}^{(i)\\top}$',
		'Decode: $s_{ij} = (\\tilde q_i \\cdot c_j + q^R_i \\cdot k^R_j)/\\sqrt{192}$ reads $C$ and $K^R$ from the cache',
		'Decode: $z_i = a_i C$ reads $C$ again; $o_i = z_i W_{UV}^{(i)}$; concat, $W_O$ gives $y_t$. No $K^C_i$ or $V_i$ is ever formed',
	],
	draw: (s) => {
		const dec = s >= 5;
		const q = dec ? s >= 6 : s >= 2;
		const n = dec ? 1 : 4;
		const st = dec ? s >= 5 : s >= 1;
		return (
			<>
				<Title>{dec ? 'DECODE: one new token, read the cache, never build keys or values' : 'PREFILL: all prompt tokens at once, keys and values are built'}</Title>
				<T x={1088} y={546} a="end" c="muted" size={13}>
					{'one head i is drawn; every head repeats the per-head part. Toy sizes; real DeepSeek-V2 sizes in brackets'}
				</T>
				{/* down-projections */}
				<Mat x={88} y={250} rows={n} cols={8} cw={11} ch={18} c="grey" v={() => (dec ? 50 : 24)} label={dec ? 'x_t' : 'X'} sub={dec ? '1 × d (5120)' : 'T × d (5120)'} />
				{(dec ? ['the'] : ['The', 'cat', 'sat', 'on']).map((w, i) => (
					<T key={w} x={34} y={250 + (i - (n - 1) / 2) * 18} a="end" size={12.5} c={dec ? 'red' : 'text'}>
						{w}
					</T>
				))}
				{[
					{ y: 116, cols: 5, l: 'W_{DQ}', sub: "d × d_c' (5120×1536)" },
					{ y: 260, cols: 4, l: 'W_{DKV}', sub: 'd × d_c (5120×512)' },
					{ y: 456, cols: 2, l: 'W_{KR}', sub: 'd × d_R (5120×64)' },
				].map((m) => (
					<g key={m.l}>
						<Arr p={[138, 250, 226 - m.cols * 6, m.y]} flow={s === 0 || s === 5} />
						<Mat x={234} y={m.y} rows={8} cols={m.cols} cw={12} ch={10} c="tan" label={m.l} sub={m.sub} hot={s === 0 || s === 5} />
					</g>
				))}
				<Arr p={[270, 116, 318, 116]} />
				<Mat x={356} y={116} rows={n} cols={5} cw={12} ch={16} c="orange" v={() => 42} label="c^Q" sub={`${dec ? '1' : 'T'} × d_c' (1536)`} />
				<Arr p={[264, 260, 326, 260]} />
				<Mat x={356} y={260} rows={n} cols={4} cw={12} ch={14} c="blue" v={() => (dec ? 75 : 42)} label={dec ? 'c_t' : 'C'} sub={`${dec ? '1' : 'T'} × d_c (512)`} />
				{/* cache */}
				<Panel x={318} y={352} w={148} h={172} c="blue" dash hot={s === 1 || s === 5} />
				<T x={392} y={540} c="blue" b size={13}>
					KV cache (this layer)
				</T>
				<G o={st || dec}>
					<Mat x={360} y={402} rows={dec ? 5 : 4} cols={4} cw={12} ch={14} c="blue" v={(i) => (dec && i === 4 ? 80 : 42)} />
					<T x={394} y={402} a="start" c="blue" size={12.5}>
						{'C: latents c_j\n(512)'}
					</T>
				</G>
				<Arr p={[346, dec ? 292 : 312, 346, 362]} c="blue" on={st} flow={s === 1 || s === 5} />
				<G o={st}>
					<T x={360} y={334} a="start" c="blue" b size={13}>
						{dec ? 'append' : 'store'}
					</T>
				</G>
				<Arr p={[252, 484, 338, 484]} c="violet" on={st} flow={s === 1 || s === 5} />
				<G o={st}>
					<T x={290} y={470} c="violet" b size={13}>
						RoPE
					</T>
					<Mat x={358} y={484} rows={dec ? 5 : 4} cols={2} cw={12} ch={14} c="violet" v={(i) => (dec && i === 4 ? 85 : 45)} />
					<T x={380} y={484} a="start" c="violet" size={12.5}>
						{'K^R: RoPE keys\nk_j^R (64)'}
					</T>
				</G>
				{/* query side */}
				{[
					{ y: 96, l: 'W_{UQ}^{(i)}', o: dec ? 'q_i^C' : 'Q_i^C', c: 'orange' as Hue, sub: '(1536×128)', d: '(128)' },
					{ y: 204, l: 'W_{QR}^{(i)}', o: dec ? 'q_i^R' : 'Q_i^R', c: 'violet' as Hue, sub: '(1536×64)', d: '(64)' },
				].map((m) => (
					<g key={m.l}>
						<Arr p={[392, 116, 478, m.y]} on={q} flow={s === 2 || s === 6} />
						<G o={q} d={0.3}>
							<Mat x={496} y={m.y} rows={5} cols={2} cw={12} ch={10} c="tan" label={m.l} sub={m.sub} ls={14} />
						</G>
						<Arr p={[516, m.y, 566, m.y]} c={m.c === 'violet' ? 'violet' : 'grey'} on={q} d={0.4} />
						{m.c === 'violet' && (
							<G o={q} d={0.4}>
								<T x={541} y={m.y - 14} c="violet" b size={12.5}>
									RoPE
								</T>
							</G>
						)}
						<G o={q} d={0.7}>
							<Mat x={584} y={m.y} rows={n} cols={2} cw={12} ch={14} c={m.c} v={() => 45} label={m.o} sub={m.d} ls={14} />
						</G>
					</g>
				))}
				<Page on={!dec}>
					{[
						{ y: 312, l: 'W_{UK}^{(i)}', o: 'K_i^C', c: 'orange' as Hue },
						{ y: 420, l: 'W_{UV}^{(i)}', o: 'V_i', c: 'green' as Hue },
					].map((m) => (
						<g key={m.l}>
							<Arr p={[390, 262, 500, m.y]} on={s >= 3 && !dec} flow={s === 3} />
							<G o={s >= 3} d={0.3}>
								<Mat x={520} y={m.y} rows={4} cols={2} cw={12} ch={12} c="tan" label={m.l} sub="(512×128)" ls={14} />
							</G>
							<Arr p={[540, m.y, 584, m.y]} on={s >= 3} d={0.4} />
							<G o={s >= 3} d={0.7}>
								<Mat x={604} y={m.y} rows={4} cols={2} cw={12} ch={14} c={m.c} v={() => 45} label={m.o} sub="T × d_k" ls={14} />
							</G>
						</g>
					))}
					<Arr p={[606, 98, 684, 190]} c="orange" on={s >= 4} flow={s === 4} />
					<Arr p={[606, 206, 684, 206]} c="violet" on={s >= 4} flow={s === 4} />
					<Arr p={[626, 308, 684, 222]} c="orange" on={s >= 4} flow={s === 4} />
					<Arr p={[468, 492, 716, 290]} bend={-110} c="violet" on={s >= 4} flow={s === 4} />
					<G o={s >= 4} d={0.4}>
						<Mat x={722} y={206} rows={4} cols={4} cw={15} c="red" cc={(i, j) => (j > i ? 'grey' : 'red')} v={(i, j) => (j > i ? 12 : 38)} label="S_i" sub={'T × T,\ncausal mask'} />
					</G>
					<Arr p={[758, 206, 802, 206]} on={s >= 4} d={0.7} />
					<G o={s >= 4} d={0.9}>
						<Mat x={838} y={206} rows={4} cols={4} cw={15} c="red" cc={(i, j) => (j > i ? 'grey' : 'red')} v={(i, j) => (j > i ? 12 : 25 + ((i * 3 + j * 5) % 4) * 12)} label="A_i" sub="softmax" />
					</G>
					<Arr p={[874, 206, 902, 206]} on={s >= 4} d={1.1} />
					<Arr p={[626, 426, 916, 250]} bend={-36} c="green" on={s >= 4} d={1.1} />
					<G o={s >= 4} d={1.3}>
						<Mat x={920} y={206} rows={4} cols={2} cw={12} ch={16} c="green" v={() => 45} label="O_i = A_iV_i" ls={14} />
						<Arr p={[938, 206, 964, 206]} />
						<T x={990} y={206} size={14}>
							{'concat\n× W_O'}
						</T>
						<Arr p={[1014, 206, 1036, 206]} />
						<Mat x={1068} y={206} rows={4} cols={5} cw={10} ch={16} c="grey" label="Y" sub="T × d" />
					</G>
				</Page>
				<Page on={dec}>
					<Arr p={[604, 96, 640, 96]} on={s >= 6} d={0.8} />
					<G o={s >= 6} d={0.9}>
						<Mat x={676} y={96} rows={2} cols={4} cw={14} ch={14} c="tan" label="W_{UK}^{(i)⊤}" ls={14} hot={s === 6} />
						<Mat x={792} y={96} rows={1} cols={4} cw={14} ch={16} c="orange" v={() => 45} label="q̃_i" sub="1 × d_c (512)" />
						<T x={676} y={148} c="orange" b size={12.5}>
							{'ABSORB: key up-proj\nmoves onto the query'}
						</T>
					</G>
					<Arr p={[710, 96, 756, 96]} on={s >= 6} d={1.1} />
					<Arr p={[826, 98, 872, 210]} bend={14} c="orange" on={s >= 7} flow={s === 7} />
					<Arr p={[604, 206, 820, 222]} bend={8} c="violet" on={s >= 7} flow={s === 7} />
					<Arr p={[468, 396, 820, 232]} bend={-22} c="blue" on={s >= 7} flow={s === 7} />
					<Arr p={[468, 492, 862, 248]} bend={-44} c="violet" on={s >= 7} flow={s === 7} />
					<G o={s >= 7} d={0.5}>
						<T x={646} y={296} c="blue" b size={13}>
							read C
						</T>
						<T x={596} y={398} c="violet" b size={13}>
							{'read K^R'}
						</T>
						<Mat x={872} y={228} rows={1} cols={5} cw={17} ch={18} c="red" />
						<T x={926} y={228} a="start" math>
							{'s_i  (1 × T)'}
						</T>
					</G>
					<Arr p={[884, 246, 884, 292]} on={s >= 8} />
					<G o={s >= 8} d={0.3}>
						<Mat x={884} y={308} rows={1} cols={5} cw={17} ch={18} c="red" />
						<T x={938} y={308} a="start" math>
							{'a_i  (softmax)'}
						</T>
					</G>
					<Arr p={[870, 324, 826, 430]} on={s >= 8} d={0.5} />
					<Arr p={[468, 424, 744, 446]} bend={-30} c="blue" on={s >= 8} flow={s === 8} />
					<G o={s >= 8} d={0.7}>
						<T x={608} y={504} c="blue" b size={13}>
							read C again
						</T>
						<Mat x={784} y={444} rows={1} cols={4} cw={16} ch={18} c="blue" v={() => 45} label="z_i = a_iC" sub={'1 × d_c'} ls={14} />
						<Arr p={[822, 444, 850, 444]} />
						<Mat x={874} y={444} rows={4} cols={2} cw={13} ch={12} c="tan" label="W_{UV}^{(i)}" sub="(512×128)" ls={14} />
						<Arr p={[894, 444, 920, 444]} />
						<Mat x={942} y={444} rows={1} cols={2} cw={14} ch={18} c="green" v={() => 45} label="o_i" />
						<Arr p={[962, 444, 982, 444]} />
						<T x={1008} y={444} size={13}>
							{'concat\n× W_O'}
						</T>
						<Arr p={[1032, 444, 1050, 444]} />
						<Mat x={1074} y={444} rows={1} cols={4} cw={9} ch={18} c="grey" label="y_t" />
					</G>
				</Page>
			</>
		);
	},
};

/* 6 ── cache per token on a log scale ────────────────────────────────────── */
const CP: [string, number, string, Hue][] = [
	['MHA', 32768, '32,768  (3.75 MiB/token over 60 layers)', 'grey'],
	['GQA-8', 2048, '2,048  (240.0 KiB/token over 60 layers; 16× smaller)', 'blue'],
	['MLA', 576, '576  (67.5 KiB/token over 60 layers; 57× smaller)', 'green'],
	['MQA', 256, '256  (30.0 KiB/token over 60 layers; 128× smaller)', 'violet'],
];
const cachePerToken: Scene = {
	w: 900,
	h: 360,
	dur: 3,
	caps: [
		'**MHA** caches $2 \\cdot h \\cdot d_k = 32{,}768$ numbers per token per layer',
		'**GQA-8** caches $2 \\cdot G \\cdot d_k = 2{,}048$: 16× smaller',
		'**MLA** caches $d_c + d_R = 576$: 57× smaller',
		'**MQA** caches $2 \\cdot d_k = 256$: 128× smaller',
	],
	draw: (s) => {
		const lx = (v: number) => 80 + (Math.log10(v) - 2) * 195;
		return (
			<>
				<T x={80} y={14} a="start">
					DeepSeek-V2 attention shape: 128 heads, head size 128, BF16
				</T>
				<line x1={80} y1={34} x2={80} y2={306} stroke="var(--fn-muted)" />
				<line x1={80} y1={306} x2={880} y2={306} stroke="var(--fn-muted)" />
				{[100, 1000, 10000, 100000].map((v) => (
					<g key={v}>
						<line x1={lx(v)} y1={306} x2={lx(v)} y2={312} stroke="var(--fn-muted)" />
						<T x={lx(v)} y={323} c="muted" size={13}>
							{v.toLocaleString('en-US')}
						</T>
					</g>
				))}
				<T x={480} y={346} c="muted" size={14}>
					numbers cached per token per layer (log scale)
				</T>
				{CP.map(([n, v, t, c], i) => (
					<g key={n}>
						<T x={70} y={66 + i * 66} a="end" b>
							{n}
						</T>
						<Bar x={80} y={46 + i * 66} w={lx(v) - 80} h={40} c={c} on={s >= i} />
						<G o={s >= i} d={0.6}>
							<T x={lx(v) + 12} y={66 + i * 66} a="start" size={14}>
								{t}
							</T>
						</G>
					</g>
				))}
			</>
		);
	},
};

export const mlaScenes = { gqaToMla, queryCompression, absorb, decoupledRope, mlaLayer, cachePerToken };
