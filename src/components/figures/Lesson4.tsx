/** Animations for "FlashAttention". Labels and numbers come from the note's own figures. */
import FigurePlayer, { type FigureProps } from './FigurePlayer';
import { Arr, Bar, Box, Cells, G, Mat, Num, Panel, T, hue, soft, type Hue, type Scene } from './kit';

/* 1 ── the machine and the five data moves ───────────────────────────────── */
const gpuSystem: Scene = {
	w: 1040,
	h: 520,
	dur: 3.6,
	caps: [
		'The CPU runs the program; the GPU has HBM, an L2 cache shared by all SMs, and 108 SMs. Inside one SM: compute units, registers and SRAM',
		'**1** CPU RAM → HBM: data is copied over PCIe, once',
		'**2** The CPU sends a launch command to the SMs: a short command, no data',
		'**3** HBM → SRAM: each SM loads its block from HBM, through L2',
		'**4** Compute: SRAM → registers → compute units, and the results back',
		'**5** SRAM → HBM: results are written from the SM back to HBM. When the kernel ends, everything in SRAM is lost',
	],
	draw: (s) => {
		const mv = (n: number) => s === n;
		return (
			<>
				<Panel x={214} y={8} w={820} h={504} />
				<T x={1020} y={28} a="end" b size={17}>
					GPU (A100)
				</T>
				<Panel x={8} y={90} w={156} h={134} hot={mv(2)} />
				<T x={86} y={112} b>
					CPU
				</T>
				<T x={86} y={168} c="muted" size={13}>
					{'runs the program,\ndecides what to\ncompute next,\nlaunches kernels'}
				</T>
				<line x1={86} y1={224} x2={86} y2={300} stroke="var(--fn-muted)" />
				<Panel x={8} y={300} w={156} h={134} hot={mv(1)} />
				<T x={86} y={322} b>
					CPU RAM
				</T>
				<T x={86} y={378} c="muted" size={13}>
					{'(host memory)\nholds the dataset\nbefore it goes\nto the GPU'}
				</T>
				<Panel x={234} y={90} w={156} h={400} c="blue" hot={mv(1) || mv(3) || mv(5)} />
				<T x={312} y={112} c="blue" b>
					HBM
				</T>
				<T x={312} y={134} c="muted" size={12.5}>
					= VRAM = GPU memory
				</T>
				<T x={312} y={172} c="muted" size={12.5}>
					{'weights, activations,\nQ, K, V, … : every\ntensor lives here'}
				</T>
				{[0, 1, 2].map((g) => (
					<Cells key={g} x={260} y={208 + g * 82} rows={4} cols={1} cw={104} ch={16} c="blue" v={() => 34} o={(i) => (g === 1 && i === 1 && s < 1 ? 0.35 : 1)} />
				))}
				<T x={312} y={472} c="blue" b>
					40 or 80 GB
				</T>
				<Panel x={424} y={90} w={54} h={400} c="orange" hot={mv(3) || mv(5)} />
				<T x={451} y={290} rot={-90} c="orange" b size={14}>
					L2 cache 40 MB, shared by all SMs
				</T>
				{Array.from({ length: 12 }, (_, n) => {
					const z = n === 2;
					return (
						<Box key={n} x={536 + (n % 3) * 48} y={148 + Math.floor(n / 3) * 76} w={42} h={66} c="green" size={13} hot={mv(2) || (z && s >= 3)} fill={z ? soft('green', 45) : undefined}>
							SM
						</Box>
					);
				})}
				<T x={584} y={440} c="green" b size={14}>
					… 108 SMs in total
				</T>
				<T x={584} y={464} c="muted" size={12.5}>
					(streaming multiprocessors)
				</T>
				<path d="M654 115 L712 52 M654 181 L712 490" stroke={hue('green')} strokeDasharray="5 4" fill="none" />
				<Panel x={712} y={50} w={310} h={442} c="green" />
				<T x={867} y={70} c="green" b size={16}>
					Inside one SM
				</T>
				<Panel x={728} y={88} w={278} h={132} c="red" fill="var(--fn-surface)" hot={mv(4)} />
				<T x={867} y={104} c="red" b>
					compute units
				</T>
				<T x={800} y={124} size={12.5}>
					4 Tensor Cores
				</T>
				<Cells x={744} y={134} rows={1} cols={4} cw={28} ch={54} c="red" gap={4} />
				<T x={800} y={204} c="muted" size={12.5}>
					matrix multiply
				</T>
				<T x={932} y={124} size={12.5}>
					64 CUDA cores
				</T>
				<Cells x={884} y={134} rows={8} cols={8} cw={12} ch={6.8} c="red" gap={1.4} />
				<T x={932} y={204} c="muted" size={12.5}>
					add, max, exp, …
				</T>
				<Panel x={728} y={256} w={278} h={62} c="violet" hot={mv(4)} />
				<T x={867} y={276} c="violet" b>
					registers 256 KB
				</T>
				<T x={867} y={300} c="muted" size={12.5}>
					the numbers being worked on right now
				</T>
				<Panel x={728} y={354} w={278} h={124} c="green" fill={soft('green', s >= 3 && s < 5 ? 32 : 12)} hot={mv(3) || mv(4) || mv(5)} />
				<T x={867} y={374} c="green" b>
					SRAM 192 KB
				</T>
				<T x={867} y={424} c="muted" size={12.5}>
					{"shared memory + L1 cache\n(up to 164 KB usable as shared memory)\nthe kernel's workspace for one block of data"}
				</T>
				<Arr p={[166, 368, 232, 368]} c="blue" w={3} on={s >= 1} flow={mv(1)} />
				<T x={190} y={348} c="muted" size={12.5}>
					PCIe
				</T>
				<G o={s >= 1}>
					<Num x={198} y={394} n="1" c="blue" hot={mv(1)} />
				</G>
				<Arr p={[166, 130, 190, 60]} head={false} on={s >= 2} />
				<Arr p={[190, 60, 584, 60]} head={false} on={s >= 2} d={0.3} />
				<Arr p={[584, 60, 584, 108]} on={s >= 2} d={0.6} flow={mv(2)} />
				<G o={s >= 2}>
					<Num x={190} y={38} n="2" c="grey" hot={mv(2)} />
					<T x={234} y={40} a="start" c="muted" size={13}>
						launch: a short command, no data
					</T>
				</G>
				<Arr p={[392, 250, 422, 250]} c="green" w={3} on={s >= 3} flow={mv(3)} />
				<Arr p={[480, 250, 512, 250]} c="green" w={3} on={s >= 3} d={0.4} flow={mv(3)} />
				<G o={s >= 3}>
					<Num x={407} y={278} n="3" c="green" hot={mv(3)} />
				</G>
				<Arr p={[800, 352, 800, 320]} c="violet" w={2.6} on={s >= 4} flow={mv(4)} />
				<Arr p={[800, 254, 800, 222]} c="red" w={2.6} on={s >= 4} d={0.5} flow={mv(4)} />
				<Arr p={[934, 222, 934, 254]} c="violet" w={2.6} on={s >= 4} d={1.2} flow={mv(4)} />
				<Arr p={[934, 320, 934, 352]} c="green" w={2.6} on={s >= 4} d={1.7} flow={mv(4)} />
				<G o={s >= 4}>
					<Num x={772} y={238} n="4" c="red" hot={mv(4)} />
				</G>
				<Arr p={[512, 350, 480, 350]} c="orange" w={3} on={s >= 5} flow={mv(5)} />
				<Arr p={[422, 350, 392, 350]} c="orange" w={3} on={s >= 5} d={0.4} flow={mv(5)} />
				<G o={s >= 5}>
					<Num x={407} y={378} n="5" c="orange" hot={mv(5)} />
				</G>
			</>
		);
	},
};

/* 2 ── size against speed ────────────────────────────────────────────────── */
const LV: { n: string; mb: number; sz: string; gbs: number; sp: string; c: Hue }[] = [
	{ n: 'SRAM\n(all 108 SMs)', mb: 21, sz: '21 MB\n(192 KB per SM)', gbs: 19000, sp: '~19 TB/s', c: 'green' },
	{ n: 'L2 cache', mb: 40, sz: '40 MB', gbs: 7200, sp: '7.2 TB/s', c: 'orange' },
	{ n: 'HBM', mb: 40000, sz: '40 GB', gbs: 1555, sp: '1.6 TB/s', c: 'blue' },
	{ n: 'PCIe link\n(CPU ↔ GPU)', mb: 0, sz: '', gbs: 64, sp: '0.064 TB/s', c: 'grey' },
];
const ladder: Scene = {
	w: 940,
	h: 390,
	dur: 3.4,
	caps: [
		'**SRAM:** 21 MB in total (192 KB per SM), about 19 TB/s',
		'**L2 cache:** 40 MB, 7.2 TB/s',
		'**HBM:** 40 GB, 1.6 TB/s',
		'**PCIe link** (CPU ↔ GPU): 0.064 TB/s',
		'Compute for comparison: Tensor Cores do 312 trillion 16-bit operations per second, about 200 for every byte HBM can deliver',
	],
	draw: (s) => {
		const szw = (mb: number) => (mb ? Math.log10(mb) * 62 : 0);
		const spw = (g: number) => (Math.log10(g) - 1) * 80;
		return (
			<>
				<T x={210} y={14}>
					size (log scale): bigger to the left
				</T>
				<T x={730} y={14}>
					speed = bandwidth (log scale): faster to the right
				</T>
				{LV.map((l, i) => {
					const y = 40 + i * 70;
					const w = szw(l.mb);
					return (
						<g key={l.n}>
							<g transform={`rotate(180 390 ${y + 22})`}>
								<Bar x={390} y={y} w={w} h={44} c={l.c} on={s >= i} />
							</g>
							<G o={s >= i} d={0.6}>
								<T x={382 - w} y={y + 22} a="end" size={14}>
									{l.sz}
								</T>
							</G>
							<G o={s >= i ? 1 : 0.35}>
								<T x={400} y={y + 22} a="start" b size={14}>
									{l.n}
								</T>
							</G>
							<Bar x={550} y={y} w={spw(l.gbs)} h={44} c={l.c} on={s >= i} d={0.3} />
							<G o={s >= i} d={0.9}>
								<T x={558 + spw(l.gbs)} y={y + 22} a="start" size={14}>
									{l.sp}
								</T>
							</G>
						</g>
					);
				})}
				<line x1={60} y1={318} x2={390} y2={318} stroke="var(--fn-muted)" />
				<line x1={550} y1={318} x2={900} y2={318} stroke="var(--fn-muted)" />
				{['1 MB', '10 MB', '100 MB', '1 GB', '10 GB', '100 GB'].map((t, i) => (
					<T key={t} x={390 - i * 62} y={332} c="muted" size={11.5}>
						{t}
					</T>
				))}
				{['10 GB/s', '100 GB/s', '1 TB/s', '10 TB/s'].map((t, i) => (
					<T key={t} x={550 + i * 80} y={332} c="muted" size={11.5}>
						{t}
					</T>
				))}
				<G o={s >= 4}>
					<T x={470} y={370} c="red">
						Compute for comparison: Tensor Cores do 312 trillion 16-bit operations per second, about 200 for every byte HBM can deliver.
					</T>
				</G>
			</>
		);
	},
};

/* 3 ── tiled matrix multiply ─────────────────────────────────────────────── */
const matmul: Scene = {
	w: 1000,
	h: 580,
	dur: 3.4,
	caps: [
		'**1** Copy A and B to the GPU',
		'**2** Split C into 3 × 3 tiles: 9 thread blocks, spread over the SMs. Tile C₂₃ needs row strip 2 of A and column strip 3 of B',
		'**3** $k = 1$: load $A_{21}$ and $B_{13}$ from HBM into SRAM',
		'**4** Tensor Cores multiply them and add the result into the C tile (kept on chip)',
		'**5** Next $k$: ③ ④ again with the next pair, $A_{22}$ and $B_{23}$',
		'**5** Next $k$: ③ ④ again with the next pair, $A_{23}$ and $B_{33}$. $C_{23}$ is now complete: $C_{23} = A_{21}B_{13} + A_{22}B_{23} + A_{23}B_{33}$',
		'**6** Write the finished C tile to HBM, once. The other 8 tiles run at the same time on other SMs',
	],
	draw: (s) => {
		const k = s < 2 ? -1 : s <= 3 ? 0 : s === 4 ? 1 : 2;
		const c = 20;
		const grid = (x: number, col: Hue, strong: (i: number, j: number) => boolean) => (
			<>
				<Cells x={x} y={76} rows={6} cols={6} cw={c} c={col} v={(i, j) => (strong(i >> 1, j >> 1) ? 48 : 12)} gap={1} />
				{[0, 1, 2, 3].map((g) => (
					<path key={g} d={`M${x + g * 40} 76 v120 M${x} ${76 + g * 40} h120`} stroke={hue(col)} strokeWidth={1.6} fill="none" />
				))}
			</>
		);
		const A = 262;
		const B = 480;
		const C = 710;
		const px = [40, 334, 628];
		return (
			<>
				<Panel x={168} y={8} w={824} h={244} c="blue" />
				<T x={182} y={26} a="start" c="blue" b>
					HBM
				</T>
				<T x={222} y={26} a="start" c="muted" size={13}>
					A, B and C live here in full
				</T>
				<Panel x={8} y={50} w={110} h={104} />
				<T x={63} y={72} b>
					CPU RAM
				</T>
				<T x={63} y={104} c="muted">
					A, B
				</T>
				<T x={63} y={182} c="muted" size={13}>
					{'① copy A and B\nto the GPU'}
				</T>
				<Arr p={[122, 100, 166, 100]} c="blue" w={3} flow={s === 0} />
				<Num x={144} y={76} n="1" c="blue" hot={s === 0} />
				<T x={A + 60} y={58} b>
					A
				</T>
				<T x={B + 60} y={58} b>
					B
				</T>
				<T x={C + 60} y={58} b>
					C = AB
				</T>
				{grid(A, 'blue', (i) => s >= 1 && i === 1)}
				{grid(B, 'orange', (_, j) => s >= 1 && j === 2)}
				{grid(C, 'violet', (i, j) => s >= 6 && i === 1 && j === 2)}
				<T x={A + 60} y={210} c="muted" size={13}>
					M × K
				</T>
				<T x={B + 40} y={210} c="muted" size={13}>
					K × N
				</T>
				<T x={C + 60} y={210} c="muted" size={13}>
					M × N
				</T>
				<T x={(A + 120 + B) / 2} y={136} size={24}>
					×
				</T>
				<T x={(B + 120 + C) / 2} y={136} size={24}>
					=
				</T>
				<G o={s >= 1}>
					<T x={A - 6} y={136} a="end" c="blue" size={13}>
						row strip 2
					</T>
					<T x={B + 128} y={96} a="start" c="orange" size={13}>
						{'column\nstrip 3'}
					</T>
					{[0, 1, 2].map((n) => (
						<g key={n}>
							<T x={A + 20 + n * 40} y={136} b size={13}>
								{`A_{2${n + 1}}`}
							</T>
							<T x={B + 100} y={96 + n * 40} b size={13}>
								{`B_{${n + 1}3}`}
							</T>
						</g>
					))}
					<Box x={C + 100} y={136} w={40} h={40} c="violet" size={13} b hot={s === 1 || s === 6} fill="none">
						{'C_{23}'}
					</Box>
					<Num x={C + 142} y={72} n="2" c="violet" hot={s === 1} />
					<T x={C + 134} y={132} a="start" c="muted" size={13}>
						{'split C into\n3 × 3 tiles:\n9 thread blocks,\nspread over\nthe SMs'}
					</T>
				</G>
				<Panel x={8} y={284} w={984} h={288} c="green" />
				<T x={24} y={536} a="start" c="green" b>
					{'SM running the thread block for tile C_{23}'}
				</T>
				<T x={24} y={558} a="start" c="muted" size={13}>
					the other 8 tiles run at the same time on other SMs
				</T>
				{[0, 1, 2].map((n) => {
					const x = px[n];
					const on = k >= n;
					return (
						<g key={n}>
							<G o={on ? 1 : 0.18}>
								<Panel x={x} y={300} w={262} h={212} c="green" fill="var(--fn-surface)" />
								<T x={x + 236} y={318} b>
									{`k = ${n + 1}`}
								</T>
								{(
									[
										[44, 'blue', `A_{2${n + 1}}`],
										[122, 'orange', `B_{${n + 1}3}`],
									] as [number, Hue, string][]
								).map(([dx, col, t]) => (
									<g key={t}>
										<Cells x={x + dx - 20} y={352} rows={2} cols={2} cw={20} c={col} v={() => 45} />
										<T x={x + dx} y={408}>
											{t}
										</T>
									</g>
								))}
								<T x={x + 83} y={372} size={20}>
									×
								</T>
								<T x={x + 164} y={372} size={18}>
									+=
								</T>
								<Cells x={x + 190} y={352} rows={2} cols={2} cw={20} c="violet" v={() => (n === 0 && s < 3 ? 3 : 25 + n * 25)} />
								<T x={x + 210} y={408} size={14}>
									{'C_{23} so far'}
								</T>
								<T x={x + 131} y={454} c="muted" size={13}>
									{n === 0 ? '③ load A_{21} and B_{13} from HBM into SRAM\n④ Tensor Cores multiply them and add\nthe result into the C tile (kept on chip)' : `③ ④ again with the next pair:\nA_{2${n + 1}} and B_{${n + 1}3}`}
								</T>
								{n === 2 && (
									<T x={x + 131} y={494} c="violet" size={12.5}>
										{'C_{23} = A_{21}B_{13} + A_{22}B_{23} + A_{23}B_{33}'}
									</T>
								)}
							</G>
							<Arr p={[A + 20 + n * 40, 158, x + 44, 348]} c="blue" on={on} flow={k === n && s !== 3 && s < 6} o={k === n ? 1 : 0.35} />
							<Arr p={[B + 100, 104 + n * 40, x + 122, 348]} c="orange" on={on} flow={k === n && s !== 3 && s < 6} o={k === n ? 1 : 0.35} />
							{n > 0 && (
								<G o={on}>
									<Num x={x - 16} y={372} n="5" c="grey" hot={k === n && s < 6} />
									<Arr p={[x - 30, 396, x - 3, 396]} />
								</G>
							)}
						</g>
					);
				})}
				<Arr p={[862, 372, 950, 372]} c="violet" w={3} head={false} on={s >= 6} />
				<Arr p={[950, 372, 950, 268]} c="violet" w={3} head={false} on={s >= 6} d={0.3} />
				<Arr p={[950, 268, 812, 268]} c="violet" w={3} head={false} on={s >= 6} d={0.6} />
				<Arr p={[812, 268, 812, 200]} c="violet" w={3} on={s >= 6} d={0.9} flow={s === 6} />
				<G o={s >= 6}>
					<Num x={950} y={326} n="6" c="violet" hot />
					<T x={942} y={416} c="violet" size={12.5}>
						{'write the\nfinished\nC tile to\nHBM, once'}
					</T>
				</G>
			</>
		);
	},
};

/* 4 ── standard attention as three kernels ───────────────────────────────── */
const standard: Scene = {
	w: 1000,
	h: 560,
	dur: 3.8,
	caps: [
		'**1** Q, K, V are already in HBM (made by earlier matrix multiplies)',
		'**2** Kernel 1, $S = QK^\\top/\\sqrt d$: a tiled matrix multiply; each finished tile is written to HBM',
		'All of S, $N \\times N$, 2 MiB, ends up in HBM',
		"**3** Kernel 2, $P = \\text{softmax}(S)$: read whole rows of S, find each row's max, take exp, sum, divide; write the rows of P",
		'**4** Kernel 3, $O = PV$: a tiled matrix multiply again, over blocks of P and V; write each finished O tile to HBM',
		'Red arrows: an $N \\times N$ matrix crossing between HBM and the chip (S written, S read, P written, P read)',
		'**5** P stays in HBM until the backward pass (training)',
	],
	draw: (s) => {
		const m = (x: number, l: string, c: Hue, cols: number, on: boolean, hl: (i: number, j: number) => number, sub: string) => (
			<G o={on ? 1 : 0.18}>
				<T x={x} y={62} b>
					{l}
				</T>
				<Cells x={x - (cols * 16) / 2} y={78} rows={8} cols={cols} cw={16} c={c} v={hl} gap={1} />
				<T x={x} y={224} c="muted" size={12.5}>
					{sub}
				</T>
			</G>
		);
		const Q = 74;
		const K = 146;
		const Sx = 306;
		const Px = 548;
		const V = 760;
		const O = 866;
		const ks = [
			{ x: 22, t: 'kernel 1:  S = QK^⊤/√d', n: '2', c: 'violet' as Hue, on: s >= 1, d: 'tiled matrix multiply (as in the last section)\nfor every tile of S; each finished tile is\nwritten to HBM' },
			{ x: 345, t: 'kernel 2:  P = softmax(S)', n: '3', c: 'red' as Hue, on: s >= 3, d: "read whole rows of S, find each row's max,\ntake exp, sum, divide; write the rows of P" },
			{ x: 668, t: 'kernel 3:  O = PV', n: '4', c: 'green' as Hue, on: s >= 4, d: "tiled matrix multiply again: loop over\nblocks of P's row strip and V's rows,\nwrite each finished O tile to HBM" },
		];
		const red = s >= 5;
		return (
			<>
				<Panel x={8} y={8} w={984} h={276} c="blue" />
				<T x={22} y={26} a="start" c="blue" b>
					HBM
				</T>
				<T x={66} y={26} a="start" c="muted" size={13}>
					every kernel reads its inputs from here and writes its outputs here
				</T>
				<Num x={34} y={142} n="1" c="blue" hot={s === 0} />
				{m(Q, 'Q', 'blue', 2, true, (i) => (s >= 1 && (i === 2 || i === 3) ? 60 : 16), 'N × d\n128 KiB')}
				{m(K, 'K', 'orange', 2, true, (i) => (s >= 1 && (i === 4 || i === 5) ? 60 : 16), 'N × d\n128 KiB')}
				{m(Sx, 'S = QK^⊤/√d', 'violet', 8, s >= 1, (i, j) => (s >= 2 ? (i === 2 || i === 3 ? 50 : 24) : i > 1 && i < 4 && j > 3 && j < 6 ? 65 : 5), 'N × N\n2 MiB')}
				{m(Px, 'P = softmax(S)', 'violet', 8, s >= 3, (i) => (s >= 4 ? (i === 2 || i === 3 ? 60 : 30) : i === 2 || i === 3 ? 65 : 8), 'N × N\n2 MiB')}
				{m(V, 'V', 'orange', 2, true, (i) => (s >= 4 && (i === 4 || i === 5) ? 60 : 16), 'N × d\n128 KiB')}
				{m(O, 'O = PV', 'green', 2, s >= 4, (i) => (i === 2 || i === 3 ? 60 : 20), 'N × d\n128 KiB')}
				<G o={s >= 6}>
					<Num x={630} y={96} n="5" c="red" hot />
					<T x={672} y={140} c="red" size={13}>
						{'P stays in HBM\nuntil the backward\npass (training)'}
					</T>
				</G>
				<Panel x={8} y={322} w={984} h={230} c="green" />
				<T x={24} y={538} a="start" c="green" b size={14}>
					SMs
				</T>
				<T x={60} y={538} a="start" c="muted" size={12.5}>
					three kernels, one after another; each starts with an empty SRAM
				</T>
				{ks.map((kk) => (
					<G key={kk.x} o={kk.on ? 1 : 0.18}>
						<Panel x={kk.x} y={336} w={310} h={184} c="green" fill="var(--fn-surface)" />
						<Num x={kk.x + 20} y={500} n={kk.n} c={kk.c} />
						<T x={kk.x + 40} y={500} a="start" b>
							{kk.t}
						</T>
						<T x={kk.x + 155} y={454} c="muted" size={12.5}>
							{kk.d}
						</T>
					</G>
				))}
				<G o={s >= 1 ? 1 : 0.18}>
					<Mat x={62} y={380} rows={2} cols={2} cw={18} c="blue" v={() => 48} frame={false} sub="Q block" />
					<T x={104} y={380} size={18}>
						×
					</T>
					<Mat x={146} y={380} rows={2} cols={2} cw={18} c="orange" v={() => 48} frame={false} sub="K block^⊤" />
					<T x={196} y={380} size={18}>
						→
					</T>
					<Mat x={250} y={380} rows={2} cols={2} cw={18} c="violet" v={() => 60} frame={false} sub="S tile" />
				</G>
				<G o={s >= 3 ? 1 : 0.18}>
					<Mat x={424} y={380} rows={2} cols={8} cw={15} c="violet" v={() => 34} frame={false} sub="rows of S" />
					<T x={500} y={380} size={18}>
						→
					</T>
					<Mat x={576} y={380} rows={2} cols={8} cw={15} c="violet" v={() => 60} frame={false} sub="rows of P" />
				</G>
				<G o={s >= 4 ? 1 : 0.18}>
					<Mat x={710} y={380} rows={2} cols={2} cw={18} c="violet" v={() => 60} frame={false} sub="P block" />
					<T x={746} y={380} size={18}>
						×
					</T>
					<Mat x={784} y={380} rows={2} cols={2} cw={18} c="orange" v={() => 48} frame={false} sub="V block" />
					<T x={834} y={380} size={18}>
						+=
					</T>
					<Mat x={886} y={380} rows={2} cols={2} cw={18} c="green" v={() => 60} frame={false} sub="O tile" />
				</G>
				<Arr p={[Q, 246, 62, 356]} c="blue" on={s >= 1} flow={s === 1} />
				<Arr p={[K, 246, 146, 356]} c="orange" on={s >= 1} flow={s === 1} />
				<Arr p={[250, 356, 292, 248]} c="red" w={4.5} on={s >= 1} d={0.8} flow={s === 1 || s === 2 || red} />
				<Arr p={[326, 248, 420, 356]} c="red" w={4.5} on={s >= 3} flow={s === 3 || red} />
				<Arr p={[576, 356, 540, 248]} c="red" w={4.5} on={s >= 3} d={0.8} flow={s === 3 || red} />
				<Arr p={[568, 248, 706, 356]} c="red" w={4.5} on={s >= 4} flow={s === 4 || red} />
				<Arr p={[V, 246, 782, 356]} c="orange" on={s >= 4} flow={s === 4} />
				<Arr p={[886, 356, O, 246]} c="green" on={s >= 4} d={0.8} flow={s === 4} />
				<G o={red}>
					<T x={976} y={29} a="end" c="red" size={13} b>
						{'red arrows: an N × N matrix crossing between HBM\nand the chip (S written, S read, P written, P read)'}
					</T>
				</G>
			</>
		);
	},
};

/* 5 ── the softmax needs the whole row ───────────────────────────────────── */
const needsRow: Scene = {
	w: 940,
	h: 360,
	dur: 4,
	caps: [
		'Query rows $i$ times $K_1^\\top$ gives tile 1, which sits in SRAM. Tiles 2, 3 and 4 are not made yet',
		'Softmax steps 1 and 4 need ALL of these: row max $m_i$ = max over all $N$ scores, row sum $\\ell_i$ = sum over all $N$ scores',
		'So with only tile 1 on chip, no weight $P_{ij}$ in it is final yet (step 5 divides by $\\ell_i$)',
		'Kernel 1 has to park the tile somewhere until the rest of the row exists, and the only place big enough is HBM',
		'Keeping the whole strip on chip instead: 64 rows × 1,024 scores × 4 bytes = 256 KiB > 192 KB of SRAM (and 1 MiB at $N$ = 4,096)',
	],
	draw: (s) => (
		<>
			<Mat x={52} y={76} rows={2} cols={2} cw={22} c="blue" v={() => 48} label="Q_i" sub="query rows i" />
			<T x={98} y={76} size={22}>
				×
			</T>
			{[1, 2, 3, 4].map((k) => (
				<G key={k} o={k === 1 ? 1 : 0.4}>
					<Mat x={72 + k * 70} y={76} rows={2} cols={2} cw={22} c="orange" v={() => (k === 1 ? 48 : 14)} label={`K_${k}^⊤`} hot={k === 1 && s === 0} />
				</G>
			))}
			<T x={398} y={76} size={22}>
				=
			</T>
			{[1, 2, 3, 4].map((k) => {
				const x = 472 + (k - 1) * 122;
				return (
					<g key={k} className="fk-g" style={{ transform: k === 1 && s >= 3 ? 'translate(0px, 0px)' : undefined }}>
						{k === 1 ? (
							<Mat x={x} y={76} rows={2} cols={4} cw={24} c="violet" v={() => 58} hot={s === 0 || s >= 2} />
						) : (
							<>
								<Panel x={x - 50} y={50} w={100} h={52} dash fill="none" />
								<path d={`M${x - 24} 52 v48 M${x} 52 v48 M${x + 24} 52 v48 M${x - 48} 76 h96`} stroke={hue('grey')} strokeDasharray="4 4" strokeOpacity={0.6} />
							</>
						)}
						<T x={x} y={32} c={k === 1 ? 'violet' : 'muted'} b={k === 1} size={13.5}>
							{k === 1 ? 'tile 1: in SRAM' : `tile ${k} (not yet)`}
						</T>
					</g>
				);
			})}
			<T x={655} y={120} c="muted" size={13}>
				row strip i of S: all N scores of these query rows
			</T>
			<G o={s >= 1}>
				<path d="M420 132 v14 M420 139 H890 M890 132 v14" stroke={hue('red')} strokeWidth={2.4} fill="none" />
				<T x={655} y={174} c="red">
					{'softmax steps 1 and 4 need ALL of these:\nrow max m_i = max over all N scores,  row sum ℓ_i = sum over all N scores'}
				</T>
			</G>
			<G o={s >= 2}>
				<Panel x={20} y={216} w={900} h={132} c="red" />
				<T x={42} y={242} a="start">
					{'So with only tile 1 on chip, no weight P_{ij} in it is final yet (step 5 divides by ℓ_i).'}
				</T>
			</G>
			<G o={s >= 3}>
				<T x={42} y={282} a="start">
					Kernel 1 has to park the tile somewhere until the rest of the row exists, and the only place big enough is HBM.
				</T>
			</G>
			<G o={s >= 4}>
				<T x={42} y={322} a="start" c="muted" size={14}>
					{'Keeping the whole strip on chip instead: 64 rows × 1,024 scores × 4 bytes = 256 KiB > 192 KB of SRAM (and 1 MiB at N = 4,096).'}
				</T>
			</G>
		</>
	),
};

/* 6 ── online softmax on [1, 2, 4, 3] ────────────────────────────────────── */
const onlineSoftmax: Scene = {
	w: 980,
	h: 420,
	dur: 3.8,
	caps: [
		'One row of scores, $s = [1, 2, 4, 3]$, split into two tiles that arrive one after the other',
		'**① Tile 1 arrives.** Own max $m = 2$; shifted exponentials $e^{s-2} = [0.368,\\ 1]$; own sum $\\ell = 1.368$',
		'Keep only $m = 2$ and $\\ell = 1.368$ ($m$ may be too small: a bigger score may come)',
		'**② Tile 2 arrives.** Its own max $\\tilde m = 4$; shifted exponentials $e^{s-4} = [1,\\ 0.368]$; its own sum $\\tilde\\ell = 1.368$. Tile 1 was shifted by 2 instead of 4',
		'**③ Merge.** New max $4$; fix: tile 1 × $e^{2-4}$ = × 0.135, tile 2 × $e^{4-4}$ = × 1',
		'New sum $\\ell = 0.135 \\times 1.368 + 1 \\times 1.368 = 1.553$',
		'Weights = fixed exponentials $/\\ \\ell$ = $\\text{softmax}([1, 2, 4, 3])$ exactly',
	],
	draw: (s) => {
		const line = (x: number, y: number, t: string, on: boolean, c?: Hue | 'muted', b = false) => (
			<G key={y} o={on}>
				<T x={x} y={y} a="start" size={14} c={c} b={b}>
					{t}
				</T>
			</G>
		);
		return (
			<>
				<T x={12} y={16} a="start" b size={16}>
					One row of scores, s = [1, 2, 4, 3], split into two tiles that arrive one after the other
				</T>
				{[0, 1].map((k) => (
					<G key={k} o={k === 0 || s === 0 || s >= 3 ? 1 : 0.25}>
						<Cells x={30 + k * 136} y={36} rows={1} cols={2} cw={60} ch={34} c="violet" t={(_, j) => String([1, 2, 4, 3][k * 2 + j])} size={16} />
						<T x={90 + k * 136} y={82} c="muted" size={13}>
							{`tile ${k + 1}`}
						</T>
					</G>
				))}
				<G o={s >= 1 ? 1 : 0.15}>
					<Panel x={8} y={104} w={290} h={306} c="blue" hot={s === 1 || s === 2} />
					<T x={24} y={128} a="start" c="blue" b size={16}>
						① tile 1 arrives
					</T>
				</G>
				{line(24, 164, 'own max   m = max(1, 2) = 2', s >= 1)}
				{line(24, 194, 'shifted exponentials  e^{s − 2}:', s >= 1)}
				<G o={s >= 1} d={0.4}>
					<Cells x={36} y={212} rows={1} cols={2} cw={66} ch={34} c="blue" t={(_, j) => ['0.368', '1'][j]} size={15} />
				</G>
				{line(24, 272, 'own sum   ℓ = 1.368', s >= 1)}
				{line(24, 330, 'keep only m = 2 and ℓ = 1.368\n(m may be too small:\na bigger score may come)', s >= 2, 'muted')}
				<Arr p={[300, 256, 326, 256]} w={3} on={s >= 3} />
				<G o={s >= 3 ? 1 : 0.15}>
					<Panel x={330} y={104} w={278} h={306} c="orange" hot={s === 3} />
					<T x={346} y={128} a="start" c="orange" b size={16}>
						② tile 2 arrives
					</T>
				</G>
				{line(346, 164, 'its own max   m̃ = max(4, 3) = 4', s >= 3)}
				{line(346, 194, 'shifted exponentials  e^{s − 4}:', s >= 3)}
				<G o={s >= 3} d={0.4}>
					<Cells x={358} y={212} rows={1} cols={2} cw={66} ch={34} c="orange" t={(_, j) => ['1', '0.368'][j]} size={15} />
				</G>
				{line(346, 272, 'its own sum   ℓ̃ = 1.368', s >= 3)}
				{line(346, 326, 'the new max is bigger than the old\none: tile 1 was shifted by 2\ninstead of 4', s >= 3, 'muted')}
				<Arr p={[610, 256, 636, 256]} w={3} on={s >= 4} />
				<G o={s >= 4 ? 1 : 0.15}>
					<Panel x={640} y={104} w={332} h={306} c="red" hot={s >= 4} />
					<T x={656} y={128} a="start" c="red" b size={16}>
						③ merge
					</T>
				</G>
				{line(656, 160, 'new max   m = max(2, 4) = 4', s >= 4)}
				{line(656, 192, 'fix: tile 1 × e^{2−4} = × 0.135,  tile 2 × e^{4−4} = × 1', s >= 4)}
				{line(656, 224, 'fixed exponentials  [0.050, 0.135, 1, 0.368]', s >= 4)}
				{line(656, 256, 'new sum   ℓ = 0.135 × 1.368 + 1 × 1.368 = 1.553', s >= 5)}
				{line(656, 290, 'weights = fixed exponentials / ℓ :', s >= 6)}
				<G o={s >= 6} d={0.4}>
					<Cells x={664} y={310} rows={1} cols={4} cw={68} ch={36} c="red" t={(_, j) => ['0.032', '0.087', '0.644', '0.237'][j]} size={15} b v={(_, j) => 12 + [3, 9, 50, 24][j]} />
					<T x={656} y={376} a="start" c="red">
						= softmax([1, 2, 4, 3]) exactly
					</T>
				</G>
			</>
		);
	},
};

/* 7 ── the FlashAttention kernel, one tile ───────────────────────────────── */
const kernelLoop: Scene = {
	w: 1040,
	h: 520,
	dur: 3.8,
	caps: [
		'Q, K, V, O, m, ℓ live in HBM; no $N \\times N$ matrix is ever written. Current tile: 7 ($i = 3$, $j = 2$)',
		'**1** Outer loop: load $K_2$ and $V_2$, kept for all of column $j$',
		'**2** Inner loop: load $Q_3$ and its running state $O_3, m_3, \\ell_3$',
		'**3** The score tile $S_{32} = Q_3 K_2^\\top$',
		'**4** Tile stats per row: $\\tilde m = \\text{rowmax}(S_{32})$, $\\tilde P = \\exp(S_{32} - \\tilde m)$, $\\tilde\\ell = \\text{rowsum}(\\tilde P)$',
		'**5** Merge (Steps 1 and 2): new running max and sum; $O_3$ ← rescaled old $O_3 + \\tilde P V_2$ (kept divided by $\\ell_3$)',
		'**6** Write the updated $O_3, m_3, \\ell_3$ back to HBM; drop $S_{32}$ and $\\tilde P$ (never written anywhere)',
		'**7** Next $i$ ($Q_4$, same $K_2$ and $V_2$ still in SRAM); when every $i$ is done, next $j$: load $K_3$, $V_3$ and start again from $i = 1$',
	],
	draw: (s) => {
		const qi = s >= 7 ? 3 : 2;
		const cur = s >= 7 ? 8 : 7;
		const col = (x: number, n: string, c: Hue, cols: number, blk: number, lit: boolean) => (
			<g key={n}>
				<T x={x} y={56} b>
					{n}
				</T>
				<Cells x={x - (cols * 17) / 2} y={70} rows={8} cols={cols} cw={17} c={c} v={(i) => (lit && i >> 1 === blk ? 60 : 13)} gap={1} />
			</g>
		);
		const chip = (x: number, n: string, c: Hue, cols: number, on: boolean, hot: boolean) => (
			<G key={n} o={on} d={0.4}>
				<Mat x={x} y={360} rows={2} cols={cols} cw={20} c={c} v={() => 46} label={undefined} frame={false} hot={hot} />
				<T x={x} y={394} math size={16}>
					{n}
				</T>
			</G>
		);
		return (
			<>
				<Panel x={8} y={8} w={1024} h={246} c="blue" />
				<T x={22} y={26} a="start" c="blue" b>
					HBM
				</T>
				<T x={66} y={26} a="start" c="muted" size={13}>
					Q, K, V, O, m, ℓ live here; no N × N matrix is ever written
				</T>
				{col(74, 'K', 'orange', 2, 1, s >= 1)}
				{col(166, 'V', 'orange', 2, 1, s >= 1)}
				{col(262, 'Q', 'blue', 2, qi, s >= 2)}
				{col(362, 'O', 'green', 2, qi, s >= 2)}
				{col(436, 'm', 'violet', 1, qi, s >= 2)}
				{col(482, 'ℓ', 'violet', 1, qi, s >= 2)}
				<T x={758} y={34} b>
					order the tiles of S are visited
				</T>
				{[1, 2, 3, 4].map((n) => (
					<g key={n}>
						<T x={630 + n * 50} y={56} c="orange" size={13}>{`j=${n}`}</T>
						<T x={646} y={46 + n * 42} a="end" c="blue" size={13}>{`i=${n}`}</T>
					</g>
				))}
				<Cells
					x={655}
					y={67}
					rows={4}
					cols={4}
					cw={50}
					ch={42}
					c="violet"
					t={(i, j) => String(j * 4 + i + 1)}
					size={16}
					b
					v={(i, j) => {
						const n = j * 4 + i + 1;
						return n === cur ? 70 : n < cur ? 24 : 2;
					}}
				/>
				<T x={946} y={152} c="muted" size={13}>
					{'outer loop: j\n(K/V blocks),\nleft to right\n\ninner loop: i\n(Q blocks),\ntop to bottom'}
				</T>
				<Panel x={8} y={286} w={1024} h={226} c="green" />
				<T x={24} y={474} a="start" c="green" b>
					SRAM of one SM
				</T>
				<T x={24} y={496} a="start" c="muted" size={13}>
					{'everything in this box is on chip; the S tile and P̃ are dropped after step ⑤'}
				</T>
				{chip(58, 'K_2', 'orange', 2, s >= 1, s === 1)}
				{chip(124, 'V_2', 'orange', 2, s >= 1, s === 1)}
				{chip(222, s >= 7 ? 'Q_4' : 'Q_3', 'blue', 2, s >= 2, s === 2)}
				{chip(290, s >= 7 ? 'O_4' : 'O_3', 'green', 2, s >= 2, s === 5)}
				{chip(344, s >= 7 ? 'm_4' : 'm_3', 'violet', 1, s >= 2, s === 5)}
				{chip(384, s >= 7 ? 'ℓ_4' : 'ℓ_3', 'violet', 1, s >= 2, s === 5)}
				<G o={s >= 1}>
					<Num x={28} y={326} n="1" c="orange" hot={s === 1} />
					<T x={92} y={418} c="muted" size={12.5}>
						kept for all of column j
					</T>
				</G>
				<Arr p={[74, 146, 58, 334]} c="orange" on={s >= 1} flow={s === 1} o={s <= 1 ? 1 : 0.35} />
				<Arr p={[166, 146, 124, 334]} c="orange" on={s >= 1} flow={s === 1} o={s <= 1 ? 1 : 0.35} />
				<G o={s >= 2}>
					<Num x={186} y={326} n={s >= 7 ? '7' : '2'} c="blue" hot={s === 2 || s === 7} />
				</G>
				{(
					[
						[262, 222, 'blue'],
						[354, 284, 'green'],
						[432, 340, 'violet'],
						[478, 380, 'violet'],
					] as [number, number, Hue][]
				).map(([a, b, c]) => (
					<Arr key={a} p={[a, 82 + qi * 34 + 26, b, 334]} c={c} on={s >= 2 && s !== 6} flow={s === 2 || s === 7} />
				))}
				{(
					[
						[296, 370, 'green'],
						[348, 440, 'violet'],
						[388, 486, 'violet'],
					] as [number, number, Hue][]
				).map(([a, b, c]) => (
					<Arr key={a} p={[a, 334, b, 176]} c={c} w={3} on={s === 6} flow={s === 6} />
				))}
				<G o={s === 6}>
					<Num x={470} y={270} n="6" c="green" hot />
					<T x={488} y={270} a="start" c="green" b size={14}>
						back to HBM
					</T>
				</G>
				<G o={s >= 3 && s <= 5} d={0.3}>
					<Num x={432} y={326} n="3" c="violet" hot={s === 3} />
					<Mat x={480} y={360} rows={2} cols={2} cw={20} c="violet" v={() => 60} hot={s === 3} frame={false} />
					<T x={482} y={394} math size={16}>
						{'S_{32} = Q_3K_2^⊤'}
					</T>
				</G>
				<G o={s === 6}>
					<T x={482} y={362} c="muted" size={13}>
						{'S_{32} and P̃:\ndropped'}
					</T>
				</G>
				<G o={s >= 4 && s <= 6}>
					<T x={570} y={318} a="start" b size={14}>
						④ tile stats per row:
					</T>
					<T x={570} y={374} a="start" math size={16}>
						{'m̃ = rowmax(S_{32})\nP̃ = exp(S_{32} − m̃)\nℓ̃ = rowsum(P̃)'}
					</T>
				</G>
				<G o={s >= 5 && s <= 6}>
					<T x={766} y={318} a="start" b size={14}>
						⑤ merge (Steps 1 and 2):
					</T>
					<T x={766} y={374} a="start" math size={15}>
						{'m_3, ℓ_3 ← new running max and sum\nO_3 ← rescaled old O_3 + P̃V_2\n(kept divided by ℓ_3)'}
					</T>
				</G>
				<G o={s >= 7}>
					<T x={740} y={366} size={14}>
						{'⑦ next i (Q_4, same K_2 and V_2 still in SRAM);\nwhen every i is done, next j:\nload K_3, V_3 and start again from i = 1'}
					</T>
				</G>
			</>
		);
	},
};

/* 8 ── block-sparse FlashAttention ───────────────────────────────────────── */
const SP = [
	[1, 3, 0, 0],
	[2, 4, 6, 0],
	[0, 5, 7, 9],
	[0, 0, 8, 10],
];
function TileGrid({ x, y, t, show, c, on = () => true, lab = true }: { x: number; y: number; t: (i: number, j: number) => number; show: (i: number, j: number) => boolean; c: (i: number, j: number) => Hue; on?: (i: number, j: number) => boolean; lab?: boolean }) {
	return (
		<g>
			{lab &&
				[0, 1, 2, 3].map((n) => (
					<g key={n}>
						<T x={x + n * 56 + 28} y={y - 12} c="orange" size={13}>{`j=${n + 1}`}</T>
						<T x={x - 8} y={y + n * 52 + 26} a="end" c="blue" size={13}>{`i=${n + 1}`}</T>
					</g>
				))}
			{[0, 1, 2, 3].flatMap((i) =>
				[0, 1, 2, 3].map((j) => {
					const k = on(i, j);
					return <Box key={`${i}${j}`} x={x + j * 56 + 28} y={y + i * 52 + 26} w={52} h={48} c={k ? c(i, j) : 'grey'} dash={!k} fill={k ? soft(c(i, j), show(i, j) ? 45 : 5) : 'none'} size={k ? 16 : 13}>{k ? String(t(i, j)) : 'skip'}</Box>;
				}),
			)}
		</g>
	);
}
const blockSparse: Scene = {
	w: 900,
	h: 320,
	dur: [2, 2, 2, 2.6, 3.4, 2, 2, 2, 2.6, 4],
	caps: [
		'**FlashAttention: every tile.** Column $j = 1$: tiles 1–4',
		'Column $j = 2$: tiles 5–8',
		'Column $j = 3$: tiles 9–12',
		'Column $j = 4$: tiles 13–16. 16 tiles loaded and computed',
		'**① Block-sparse:** a block mask, fixed before training, says which tiles to keep',
		'**②** The loop is Algorithm 1, but a skipped tile is never loaded and never computed. Column 1: tiles 1, 2',
		'Column 2: tiles 3, 4, 5',
		'Column 3: tiles 6, 7, 8',
		'Column 4: tiles 9, 10. 10 of 16 tiles ($s = 10/16$)',
		'**③** Traffic and arithmetic both shrink by the fraction $s$ of kept tiles; the result is approximate',
	],
	draw: (s) => (
		<>
			<T x={152} y={14} b>
				FlashAttention: every tile
			</T>
			<TileGrid x={40} y={54} t={(i, j) => j * 4 + i + 1} show={(_, j) => s >= j} c={() => 'violet'} />
			<G o={s >= 3}>
				<T x={152} y={284} c="muted" size={14}>
					16 tiles loaded and computed
				</T>
			</G>
			<G o={s >= 4 ? 1 : 0.12}>
				<T x={452} y={14} b>
					block-sparse: only tiles the mask keeps
				</T>
				<TileGrid x={340} y={54} t={(i, j) => SP[i][j]} show={(_, j) => s >= j + 5} c={() => 'violet'} on={(i, j) => SP[i][j] > 0} />
			</G>
			<G o={s >= 8}>
				<T x={452} y={284} c="muted" size={14}>
					10 of 16 tiles (s = 10/16)
				</T>
			</G>
			{[
				'① a block mask, fixed before training,\n    says which tiles to keep',
				'② the loop is Algorithm 1, but a\n    skipped tile is never loaded\n    and never computed',
				'③ traffic and arithmetic both shrink\n    by the fraction s of kept tiles;\n    the result is approximate',
			].map((t, i) => (
				<G key={t} o={s >= [4, 5, 9][i]}>
					<T x={596} y={80 + i * 82} a="start" size={14}>
						{t}
					</T>
				</G>
			))}
		</>
	),
};

/* 9 ── who does which tiles, and in what order ───────────────────────────── */
const RC: Hue[] = ['blue', 'orange', 'green', 'violet'];
const partition: Scene = {
	w: 1000,
	h: 340,
	dur: [1.8, 1.8, 1.8, 2.6, 1.8, 1.8, 1.8, 3, 4],
	caps: [
		'**FlashAttention-1:** one thread block does all 16 tiles of a head, column by column (outer loop: K/V)',
		'**FlashAttention-1:** second column, tiles 5–8, same thread block',
		'**FlashAttention-1:** third column, tiles 9–12',
		'**FlashAttention-1:** fourth column, tiles 13–16',
		'**FlashAttention-2:** one thread block per row of tiles, rows on different SMs at the same time (outer loop: Q)',
		'**FlashAttention-2:** every row moves on to its tile 2 at the same time',
		'**FlashAttention-2:** … tile 3',
		'**①** Loops swapped: a block keeps $Q_i$ and its $O_i, m_i, \\ell_i$ in SRAM for the whole row; $O_i$ is written once. **②** Rows are independent, so they run in parallel: more thread blocks for long sequences, small batches',
		'**③** Divide by $\\ell$ once at the end, not at every tile',
	],
	draw: (s) => (
		<>
			<T x={152} y={14} b size={16}>
				FlashAttention-1
			</T>
			<TileGrid x={40} y={54} t={(i, j) => j * 4 + i + 1} show={(_, j) => s >= j} c={() => 'violet'} />
			<T x={152} y={294} c="muted" size={13}>
				{'one thread block does all 16 tiles of a head,\ncolumn by column (outer loop: K/V)'}
			</T>
			<G o={s >= 4 ? 1 : 0.12}>
				<T x={472} y={14} b size={16}>
					FlashAttention-2
				</T>
				<TileGrid x={360} y={54} t={(_, j) => j + 1} show={(_, j) => s >= j + 4} c={(i) => RC[i]} />
				<T x={490} y={294} c="muted" size={13}>
					{'one thread block per row of tiles, rows on\ndifferent SMs at the same time (outer loop: Q)'}
				</T>
				{RC.map((c, i) => (
					<g key={c}>
						<Arr p={[588, 80 + i * 52, 616, 80 + i * 52]} c={c} on={s >= 4} />
						<T x={622} y={80 + i * 52} a="start" c={c} size={14}>
							{`block ${i + 1}, SM ${i + 1}`}
						</T>
					</g>
				))}
			</G>
			<G o={s >= 7}>
				<T x={738} y={34} a="start" b>
					What changes
				</T>
				<T x={738} y={84} a="start" size={13.5}>
					{'① loops swapped: a block keeps Q_i\n    and its O_i, m_i, ℓ_i in SRAM for\n    the whole row; O_i is written once'}
				</T>
				<T x={738} y={164} a="start" size={13.5}>
					{'② rows are independent, so they run\n    in parallel: more thread blocks\n    for long sequences, small batches'}
				</T>
			</G>
			<G o={s >= 8}>
				<T x={738} y={236} a="start" size={13.5}>
					{'③ divide by ℓ once at the end, not\n    at every tile'}
				</T>
			</G>
		</>
	),
};

/* 10 ── ping-pong ────────────────────────────────────────────────────────── */
const pingpong: Scene = {
	w: 960,
	h: 380,
	dur: [2, 2.4, 2, 2.4, 3, 2, 2, 2, 3.4],
	caps: [
		'**A. One group of warps, no overlap:** matmul, the Tensor Cores are busy',
		'Softmax (exp, max, sum) runs on other units: the Tensor Cores are idle while softmax runs',
		'The next matmul: busy again',
		'… and idle again during every softmax',
		'One group: idle time in every round',
		"**B. Ping-pong, two groups take turns:** group 1's matmul uses the Tensor Cores",
		'Group 1 does its softmax while group 2 uses the Tensor Cores',
		'Then they swap',
		'Two groups offset by one step: the Tensor Cores are always busy',
	],
	draw: (s) => {
		const x0 = 140;
		const seg = (x: number, y: number, w: number, t: string, c: Hue, on: boolean, idle = false) => (
			<G key={`${x}${y}`} o={on}>
				{idle ? (
					<>
						<rect x={x} y={y} width={w} height={34} fill="url(#fk-hatch)" stroke={hue('grey')} strokeOpacity={0.6} />
					</>
				) : (
					<rect x={x} y={y} width={w} height={34} fill={soft(c, 36)} stroke={hue(c)} strokeWidth={1.5} />
				)}
				{!idle && (
					<T x={x + w / 2} y={y + 17} size={13}>
						{t}
					</T>
				)}
			</G>
		);
		const m = 94;
		const q = 64;
		const nA = s >= 4 ? 8 : s + 1;
		const nB = s < 5 ? 0 : s === 8 ? 8 : s - 4;
		return (
			<>
				<T x={12} y={18} a="start" b size={16}>
					A. one group of warps, no overlap
				</T>
				<rect x={640} y={6} width={24} height={11} fill={soft('blue', 36)} stroke={hue('blue')} />
				<T x={672} y={12} a="start" size={13}>
					matmul (Tensor Cores)
				</T>
				<rect x={640} y={26} width={24} height={11} fill={soft('orange', 36)} stroke={hue('orange')} />
				<T x={672} y={32} a="start" size={13}>
					softmax: exp, max, sum (other units)
				</T>
				<T x={x0 - 10} y={69} a="end" size={14}>
					warps
				</T>
				<T x={x0 - 10} y={111} a="end" size={14}>
					Tensor Cores
				</T>
				{Array.from({ length: 8 }, (_, n) => {
					const x = x0 + Math.floor(n / 2) * (m + q) + (n % 2) * m;
					const on = n < nA;
					return n % 2 ? [seg(x, 52, q, 'softmax', 'orange', on), seg(x, 94, q, '', 'grey', on, true)] : [seg(x, 52, m, 'matmul', 'blue', on), seg(x, 94, m, 'busy', 'blue', on)];
				})}
				<G o={s >= 4}>
					<T x={x0 + 4 * (m + q) + 10} y={111} a="start" c="muted" size={13}>
						{'idle while\nsoftmax runs'}
					</T>
				</G>
				<T x={12} y={180} a="start" b size={16}>
					B. ping-pong: two groups take turns
				</T>
				{['warp group 1', 'warp group 2', 'Tensor Cores'].map((t, i) => (
					<T key={t} x={x0 - 10} y={225 + i * 42} a="end" size={14}>
						{t}
					</T>
				))}
				{Array.from({ length: 8 }, (_, n) => {
					const x = x0 + n * 92;
					const on = n < nB;
					return [
						seg(x, 208, 92, n % 2 ? 'softmax' : 'matmul', n % 2 ? 'orange' : 'blue', on),
						n > 0 && seg(x, 250, 92, n % 2 ? 'matmul' : 'softmax', n % 2 ? 'blue' : 'orange', on),
						seg(x, 292, 92, `group ${(n % 2) + 1}`, 'blue', on),
					];
				})}
				<G o={s >= 8}>
					<T x={x0 + 8 * 92 + 8} y={309} a="start" c="green" b size={13}>
						{'always\nbusy'}
					</T>
				</G>
				<Arr p={[x0, 352, x0 + 736, 352]} />
				<T x={x0 + 368} y={368} c="muted" size={12.5}>
					time
				</T>
			</>
		);
	},
};

const scenes = { gpuSystem, ladder, matmul, standard, needsRow, onlineSoftmax, kernelLoop, blockSparse, partition, pingpong };

export default function Lesson4({ scene, ...rest }: FigureProps & { scene: keyof typeof scenes }) {
	return <FigurePlayer scene={scenes[scene]} {...rest} />;
}
