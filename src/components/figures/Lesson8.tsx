/** Animations for the RoPE context extension page. Labels and numbers come from the note's own figures. */
import FigurePlayer, { type FigureProps } from './FigurePlayer';
import { Arr, Bar, G, T, hue, type Hue, type Scene } from './kit';
import { Arc, Curve, DEG, Dial, FillCell, Hand, Line, at, rd, sample } from './plots';

const PC: Hue[] = ['blue', 'violet', 'pink', 'orange'];
const PN = ['fastest pair', 'middle pair', 'middle pair', 'slowest pair'];
const num = (n: number) => n.toLocaleString('en-US');
const slower = (k: number) => (k < 1.001 ? 'not changed' : `${Math.round(k * 10) / 10} times slower`);

/** Where the hand really stops after 1,000 and after 4,000 tokens; the many full circles are cut to a few. */
const stop = (tokens: number, i: number) => {
	const deg = (tokens / 10 ** i) * DEG;
	return deg < 2400 ? deg : 1080 + (deg % 360);
};

/* 1 ── angles seen, angles new ──────────────────────────────────────────── */
const seenAndNew: Scene = {
	w: 980,
	h: 480,
	dur: 4,
	caps: [
		'**Trained on 1,000 tokens.** The fastest pair makes 159 circles, and the two in the middle 16 and 1.6: all three see every angle.',
		'The slowest pair makes only 0.16 of a circle: it sees angles up to 57°',
		'**Run on 4,000 tokens.** The first three only repeat angles they have already seen',
		'The slowest pair goes up to 229°. Everything after 57° is new: training never had it.',
	],
	draw: (s) => {
		const T1 = ['159 circles', '16 circles', '1.6 circles', '0.16 of a circle (57°)'];
		const T2 = ['637 circles', '64 circles', '6.4 circles', '0.64 of a circle (229°)'];
		return (
			<>
				<T x={60} y={136} b>{'trained on\n1,000 tokens'}</T>
				<T x={60} y={350} b>{'run on\n4,000 tokens'}</T>
				{PC.map((c, i) => {
					const x = 226 + i * 210;
					const last = i === 3;
					const a = last ? s >= 1 : true;
					const b = last ? s >= 3 : s >= 2;
					return (
						<g key={i}>
							<T x={x} y={14} c={c} b>{PN[i]}</T>
							<T x={x} y={34} c="muted" size={12.5}>{['57°', '5.7°', '0.57°', '0.057°'][i] + ' per step'}</T>
							<Dial x={x} y={130} r={74} />
							<Arc x={x} y={130} r={74} len={a ? (last ? DEG : 360) : 0} fill />
							<Hand x={x} y={130} r={74} deg={a ? stop(1000, i) : 0} c={c} slow />
							<G o={a}>
								<T x={x} y={222} b size={14}>{T1[i]}</T>
							</G>
							<Dial x={x} y={344} r={74} />
							<Arc x={x} y={344} r={74} len={b || last ? (last ? (s >= 1 ? DEG : 0) : 360) : 0} fill />
							{last && <Arc x={x} y={344} r={74} from={DEG} len={b ? 3 * DEG : 0} c="red" fill />}
							<Hand x={x} y={344} r={74} deg={b ? stop(4000, i) : last && s >= 1 ? DEG : 0} c={c} slow />
							<G o={b}>
								<T x={x} y={436} b size={14} c={last ? 'red' : 'text'}>{T2[i]}</T>
							</G>
							{last && (
								<G o={b} d={0.6}>
									<T x={x + 40} y={326} c="green" b size={13}>seen</T>
									<T x={x - 32} y={318} c="red" b size={13}>new</T>
								</G>
							)}
						</g>
					);
				})}
				<T x={520} y={468} c="muted" size={13}>green: angles seen in training   ·   red: angles training never had</T>
			</>
		);
	},
};

/* 2 ── squeeze the positions ────────────────────────────────────────────── */
const squeeze: Scene = {
	w: 980,
	h: 400,
	dur: 4,
	caps: [
		'**Training:** positions 0 to 1,000. The slowest pair sees angles up to 57°. One mark is 100 tokens.',
		'**A longer text, no repair:** positions after 1,000 are new, and the slowest pair needs angles up to 229°',
		'**Divide every position by 4.** Start from the same 4,000 tokens…',
		'…and pack them four times closer. All of them now lie between 0 and 1,000, and the slowest pair needs only angles up to 57°.',
	],
	draw: (s) => {
		const W = 560;
		const X = 160;
		const ruler = (y: number, n: number, w: number) => (
			<>
				<rect x={X} y={y} width={W / 4} height={28} fill={hue('green')} fillOpacity={0.4} />
				{n > 10 && <rect x={X + W / 4} y={y} width={(W * 3) / 4} height={28} fill={hue('red')} fillOpacity={0.35} />}
				{Array.from({ length: n + 1 }, (_, i) => (
					<line key={i} x1={rd(X + i * w)} x2={rd(X + i * w)} y1={y} y2={y + 28} stroke="var(--fn-text)" strokeWidth={1} />
				))}
			</>
		);
		const dial = (y: number, four: boolean, on: boolean, len: number) => (
			<G o={on}>
				<Dial x={830} y={y} r={50} />
				<Arc x={830} y={y} r={50} len={DEG} fill />
				<Arc x={830} y={y} r={50} from={DEG} len={len - DEG} c="red" fill />
				<Hand x={830} y={y} r={50} deg={len} c="orange" slow />
				<T x={930} y={y} c={len > 60 ? 'red' : 'green'} b size={14}>{len > 60 ? 'up to 229°' : 'up to 57°'}</T>
			</G>
		);
		const sq = s >= 3;
		return (
			<>
				<T x={830} y={12} c="orange" b>the slowest pair</T>
				<T x={70} y={80} b size={14}>training</T>
				<T x={X} y={50} a="start" b size={14}>1,000 tokens</T>
				{ruler(66, 10, W / 40)}
				<T x={X} y={110} c="muted" size={12.5}>0</T>
				<T x={X + W / 4} y={110} c="muted" size={12.5}>1,000</T>
				<T x={X + W / 4 + 16} y={80} a="start" c="muted" size={13}>position used for the rotation</T>
				{dial(80, false, true, DEG)}
				<G o={s >= 1}>
					<T x={70} y={206} b size={14}>{'longer text,\nno repair'}</T>
					<T x={X} y={176} a="start" b size={14}>4,000 tokens</T>
					{ruler(192, 40, W / 40)}
					{[0, 1000, 2000, 3000, 4000].map((v) => (
						<T key={v} x={X + (v / 4000) * W} y={236} c="muted" size={12.5}>{num(v)}</T>
					))}
				</G>
				{dial(206, true, s >= 1, s >= 1 ? 4 * DEG : DEG)}
				<G o={s >= 2}>
					<T x={70} y={332} b size={14}>{'longer text,\npositions ÷ 4'}</T>
					<T x={X} y={302} a="start" b size={14}>4,000 tokens</T>
					<rect className="fk-rot is-slow" x={X} y={318} width={W} height={28} fill={hue(sq ? 'green' : 'red')} fillOpacity={0.36} style={{ transformOrigin: `${X}px 318px`, transform: `scaleX(${sq ? 0.25 : 1})` }} />
					{Array.from({ length: 41 }, (_, i) => (
						<g key={i} className="fk-rot is-slow" style={{ transform: `translateX(${rd((i * W) / 40 / (sq ? 4 : 1))}px)` }}>
							<line x1={X} x2={X} y1={318} y2={346} stroke="var(--fn-text)" strokeWidth={1} />
						</g>
					))}
					<T x={X} y={362} c="muted" size={12.5}>0</T>
					<G o={sq}>
						<T x={X + W / 4} y={362} c="muted" size={12.5}>1,000</T>
						<T x={X + W / 4 + 16} y={332} a="start" c="green" b size={13.5}>same tokens, packed four times closer</T>
					</G>
				</G>
				{dial(332, true, s >= 2, sq ? DEG : s === 2 ? 4 * DEG : DEG)}
			</>
		);
	},
};

/* 3 ── the fast pair crowds ─────────────────────────────────────────────── */
const crowds: Scene = {
	w: 960,
	h: 486,
	dur: 4,
	caps: [
		'**Before:** the fastest pair at gaps 0 to 4. One step is 57°, so the five arrows are spread around the circle.',
		'The score of a head that learned "one step back": gap 1 clearly wins',
		'**After, positions ÷ 4:** one step is only 14°, and the arrows crowd into the first 57°',
		'Now gap 4 wins, and its neighbours score almost the same',
	],
	draw: (s) => {
		const row = (y: number, k: number, on: boolean, bars: boolean, spread: boolean) => {
			const best = k === 1 ? 1 : 4;
			const base = y + (k === 1 ? 0 : 60);
			return (
				<>
					<G o={on}>
						<T x={64} y={y} b>{k === 1 ? 'before' : 'after,\npositions ÷ 4'}</T>
						<Dial x={250} y={y} r={84} />
						{[0, 1, 2, 3, 4].map((g) => {
							const d = (g / (spread ? 1 : k)) * DEG;
							const [lx, ly] = at(250, y, 100, d);
							return (
								<g key={g}>
									<Hand x={250} y={y} r={84} deg={d} c="blue" w={3} o={0.45 + g * 0.13} slow />
									<G o={!spread || k === 1}>
										<T x={lx} y={ly} b size={13}>{String(g)}</T>
									</G>
								</g>
							);
						})}
					</G>
					<G o={bars}>
						<Line p={[450, base, 940, base]} c="text" />
						{[0, 1, 2, 3, 4].map((g) => {
							const v = Math.cos(1 - g / k);
							const h = rd(Math.abs(v) * 78);
							const x = 470 + g * 96;
							const c: Hue = g === best ? 'blue' : 'grey';
							return (
								<g key={g}>
									{v >= 0 ? <Bar x={x} y={base} w={62} h={h} up c={c} on={bars} d={g * 0.12} /> : <rect className="fk-grow" x={x} y={base} width={62} height={h} fill={hue(c)} style={{ transformOrigin: `${x}px ${base}px`, transform: `scaleY(${bars ? 1 : 0})` }} />}
									<T x={x + 31} y={v >= 0 ? base - h - 11 : base + h + 12} b size={13.5} c={g === best ? 'blue' : 'text'}>{v.toFixed(2).replace('-', '−')}</T>
									<T x={x + 31} y={y + 113} size={13} c="muted">{String(g)}</T>
								</g>
							);
						})}
					</G>
				</>
			);
		};
		return (
			<>
				<T x={250} y={12} c="blue" b size={14}>the fastest pair at gaps 0 to 4</T>
				<T x={694} y={12} b size={14}>score of a head that learned “one step back”</T>
				{row(130, 1, true, s >= 1, true)}
				{row(344, 4, s >= 2, s >= 3, s < 2)}
				<T x={694} y={477} c="muted" size={13}>gap (tokens back)</T>
			</>
		);
	},
};

/* 4 ── how much of its speed each pair keeps ────────────────────────────── */
const POW = ['0', '1/4', '1/2', '3/4'];
const speedKept: Scene = {
	w: 980,
	h: 460,
	dur: 4.2,
	caps: [
		'**RoPE, base 10,000:** the four pairs at their original speeds',
		'**PI, everything ÷ 4:** every pair becomes 4 times slower, also the fastest one',
		'**NTK-aware, base 63,500:** the fastest pair has the power 0, so nothing changes for it',
		'The bigger the power, the more the pair is slowed: 1.6, 2.5 and 4 times. Only the slowest pair gets the full 4.',
	],
	draw: (s) => {
		const rows: [string, string, (i: number) => number, string, string[], number][] = [
			['RoPE', 'base 10,000', () => 1, '10000', ['1', '1/10', '1/100', '1/1,000'], 0],
			['PI', 'everything ÷ 4', () => 4, '4×10000', ['1/4', '1/40', '1/400', '1/4,000'], 1],
			['NTK-aware', 'base 63,500', (i) => 6.35 ** (i / 4), '63500', ['1', '1/15.9', '1/252', '1/4,000'], 2],
		];
		return (
			<>
				{PC.map((c, i) => (
					<g key={i}>
						<T x={236 + i * 206} y={14} c={c} b size={16}>{PN[i]}</T>
						{[0, 1].map((j) => (
							<T key={j} x={192 + i * 206 + j * 88} y={38} c="muted" math size={15}>{`q_${2 * i + j}`}</T>
						))}
					</g>
				))}
				{rows.map(([n, sub, k, b, v, st], r) => {
					const y = 54 + r * 138;
					return (
						<G key={n} o={s >= st}>
							<T x={126} y={y + 26} a="end" b size={16}>{n}</T>
							<T x={126} y={y + 50} a="end" c="muted" size={13}>{sub}</T>
							{PC.map((c, i) => {
								const on = r === 2 ? s >= 3 || i === 0 : true;
								const f = s >= st && (r !== 2 || s >= 3) ? k(i) : 1;
								return (
									<g key={i}>
										{[0, 1].map((j) => (
											<FillCell key={j} x={148 + i * 206 + j * 88} y={y} w={88} h={72} keep={1 / f} c={c} d={i * 0.12} size={r === 1 ? 13 : 15}>{`${b}^{${POW[i]}}`}</FillCell>
										))}
										<G o={on}>
											<T x={236 + i * 206} y={y + 88} size={13}>{`${v[i]} per step`}</T>
											<T x={236 + i * 206} y={y + 108} size={13.5} b c={c}>{r === 0 ? 'original speed' : slower(k(i))}</T>
										</G>
									</g>
								);
							})}
						</G>
					);
				})}
			</>
		);
	},
};

/* 5 ── a real head: 18 pairs, only one fully repaired ───────────────────── */
const SEEN = Array.from({ length: 18 }, (_, i) => 1e4 ** (-(i + 46) / 64) * 4095 * DEG);
const NEED = Array.from({ length: 18 }, (_, i) => Math.min(360, (1e4 * 4 ** (128 / 126)) ** (-(i + 46) / 64) * 16383 * DEG));
const realHead: Scene = {
	w: 960,
	h: 430,
	dur: 4,
	caps: [
		'A real head: the 18 pairs that did not complete a circle during training. Green: the angles each one saw.',
		'NTK-aware scaling, 4 times longer text: red shows the angles they now need but never saw',
		'One pair saw angles up to 203°, and now it needs 277°',
		'Only the very slowest pair stays fully inside the angles it knows',
	],
	draw: (s) => {
		const X = (i: number) => 78 + i * 49;
		const k = 0.93;
		return (
			<>
				{[0, 90, 180, 270, 360].map((v) => (
					<T key={v} x={60} y={rd(372 - v * k)} a="end" c="muted" size={12.5}>{String(v)}</T>
				))}
				<Line p={[68, 372, 954, 372]} />
				<Line p={[68, 372, 68, 24]} />
				<Line p={[68, rd(372 - 360 * k), 954, rd(372 - 360 * k)]} dash />
				<T x={948} y={26} a="end" c="muted" size={13}>full circle</T>
				{SEEN.map((a, i) => (
					<g key={i} className="fk-g" style={{ opacity: (s === 2 && i !== 3) || (s === 3 && i !== 17) ? 0.3 : 1 }}>
						<Bar x={X(i)} y={372} w={36} h={rd(a * k)} up c="green" d={i * 0.04} />
						<Bar x={X(i)} y={rd(372 - a * k)} w={36} h={rd((NEED[i] - a) * k)} up c="red" on={s >= 1} d={i * 0.05} />
					</g>
				))}
				<Arr p={[372, 92, X(3) + 40, 116]} c="red" on={s >= 2} />
				<G o={s >= 2}>
					<T x={382} y={92} a="start" c="red" b>{'seen up to 203°,\nnow needs 277°'}</T>
				</G>
				<T x={640} y={196} a="start" c="green" b size={14}>green: angles seen in training</T>
				<G o={s >= 1}>
					<T x={640} y={172} a="start" c="red" b size={14}>red: angles never seen in training</T>
				</G>
				<T x={X(0) + 18} y={390} size={13}>faster</T>
				<T x={956} y={390} a="end" size={13} c="orange" b>the slowest</T>
				<T x={510} y={414} c="muted" size={13}>the 18 pairs that did not complete a circle during training</T>
				<T x={16} y={200} rot={-90} c="muted" size={13}>largest angle (degrees)</T>
			</>
		);
	},
};

/* 6 ── Dynamic NTK ──────────────────────────────────────────────────────── */
const dynamicNtk: Scene = {
	w: 980,
	h: 400,
	dur: 4,
	caps: [
		'**500 tokens:** shorter than in training, so the stretch is 1 and the model is the original one',
		'**2,000 tokens:** stretch 2, base 25,200. The slow pairs become up to 2 times slower.',
		'**4,000 tokens:** stretch 4, base 63,500. The longer the text, the slower the slow pairs; the fastest pair never changes.',
	],
	draw: (s) => (
		<>
			{PC.map((c, i) => (
				<T key={i} x={260 + i * 200} y={14} c={c} b size={16}>{PN[i]}</T>
			))}
			{([[500, 1, '10,000'], [2000, 2, '25,200'], [4000, 4, '63,500']] as [number, number, string][]).map(([n, k, b], r) => (
				<G key={n} o={s >= r}>
					<T x={156} y={72 + r * 124} a="end" b size={16}>{`${num(n)} tokens`}</T>
					<T x={156} y={96 + r * 124} a="end" c="muted" size={13}>{`stretch ${k}, base ${b}`}</T>
					{PC.map((c, i) => {
						const f = k ** (i / 3);
						return (
							<g key={i}>
								{[0, 1].map((j) => (
									<FillCell key={j} x={172 + i * 200 + j * 88} y={40 + r * 124} w={88} h={72} keep={s >= r ? 1 / f : 1} c={c} d={0.3 + i * 0.12} />
								))}
								<T x={260 + i * 200} y={130 + r * 124} c={c} b size={13.5}>{slower(f)}</T>
							</g>
						);
					})}
				</G>
			))}
		</>
	),
};

/* 7 ── PI, NTK-aware and YaRN in a real head ────────────────────────────── */
const CIRC = Array.from({ length: 64 }, (_, i) => (4096 * 1e4 ** (-i / 64)) / (2 * Math.PI));
const GAM = CIRC.map((r) => Math.min(1, Math.max(0, (r - 1) / 31)));
const yarnHead: Scene = {
	w: 980,
	h: 430,
	dur: 4.4,
	caps: [
		'A real head with 64 pairs, one thin cell per pair. The 46 blue pairs completed a circle in training, the 18 orange ones did not. **PI** slows them all, also the fast ones.',
		'**NTK-aware:** the fast pairs keep their speed, but most orange pairs are not slow enough',
		'**YaRN** decides for each pair on its own. More than 32 circles in training: not changed.',
		'Less than 1 circle: all 18 pairs become 4 times slower',
		'Between 1 and 32 circles: a mix of the two speeds',
	],
	draw: (s) => {
		const X = 156;
		const cw = 12.8;
		const rows: [string, string, (i: number) => number, number][] = [
			['PI', 'every speed ÷ 4', () => 0.25, 0],
			['NTK-aware', 'bigger base', (i) => 4 ** (-i / 63), 1],
			['YaRN', 'each pair on its own', (i) => GAM[i] + (1 - GAM[i]) / 4, 2],
		];
		const zone = (i: number) => (i < 21 ? 2 : i >= 46 ? 3 : 4);
		return (
			<>
				<T x={X + 46 * cw - 8} y={14} a="end" c="blue" b size={14}>completed a circle in training</T>
				<T x={X + 46 * cw + 8} y={14} a="start" c="orange" b size={14}>did not</T>
				{rows.map(([n, sub, f, st], r) => {
					const y = 36 + r * 114;
					return (
						<G key={n} o={s >= st}>
							<T x={142} y={y + 30} a="end" b size={16}>{n}</T>
							<T x={142} y={y + 54} a="end" c="muted" size={12}>{sub}</T>
							{CIRC.map((q, i) => (
								<FillCell key={i} x={rd(X + i * cw)} y={y} w={cw} h={82} sw={0.8} keep={s >= st && (r < 2 || s >= zone(i)) ? f(i) : 1} c={q >= 1 ? 'blue' : 'orange'} d={r < 2 ? i * 0.008 : 0} />
							))}
							{r === 2 && ([[0, 21, 2], [21, 46, 4], [46, 64, 3]] as [number, number, number][]).map(([a, b, z]) => <rect key={a} className="fk-g" x={X + a * cw} y={y} width={(b - a) * cw} height={82} fill="var(--fn-surface)" style={{ opacity: s >= z ? 0 : 0.75 }} />)}
						</G>
					);
				})}
				<rect x={X + 23 * cw - 112} y={52} width={224} height={28} rx={5} fill="var(--fn-surface)" />
				<T x={X + 23 * cw} y={66} b size={14}>all slowed, also the fast ones</T>
				<G o={s >= 1}>
					<rect x={X + 55 * cw - 66} y={164} width={132} height={28} rx={5} fill="var(--fn-surface)" />
					<T x={X + 55 * cw} y={178} b size={14}>not slow enough</T>
				</G>
				<Line p={[X + 46 * cw, 4, X + 46 * cw, 352]} c="text" w={2} dash />
				{([[0, 21, 'more than 32 circles:\nnot changed', 2], [21, 46, 'between 1 and 32:\na mix', 4], [46, 64, 'less than 1:\n4 times slower', 3]] as [number, number, string, number][]).map(([a, b, t, st]) => (
					<G key={t} o={s >= st}>
						<Line p={[X + a * cw + 4, 362, X + b * cw - 4, 362]} c="text" w={2} />
						<T x={X + ((a + b) / 2) * cw} y={390} b size={13.5}>{t}</T>
					</G>
				))}
			</>
		);
	},
};

/* 8 ── a perfect match far away ─────────────────────────────────────────── */
/** Average cosine over 64 pairs, averaged over neighbouring gaps (±10%). */
const left = (g: number, base: number) => {
	let sum = 0;
	let n = 0;
	const step = Math.max(1, Math.round((0.2 * g) / 60));
	for (let x = Math.round(0.9 * g); x <= Math.round(1.1 * g); x += step, n++) for (let i = 0; i < 64; i++) sum += Math.cos(x * base ** (-i / 64));
	return sum / n / 64;
};
const LOGMAX = Math.log10(32000);
const GRID = [...new Set(sample(0, LOGMAX, 90, (l) => [Math.round(10 ** l), 0]).map(([g]) => g))];
const mPts = (base: number) => GRID.map((g): [number, number] => [100 + (Math.log10(g) / LOGMAX) * 820, 330 - left(g, base) * 290]);
const M10 = mPts(1e4);
const M500 = mPts(5e5);
const matchFar: Scene = {
	w: 960,
	h: 410,
	dur: 4,
	caps: [
		'The same perfect match at different gaps. At a small gap, all pairs still say "match".',
		'**Base 10,000:** the further away the match is, the more pairs cancel. At a gap of about 5,000 nothing is left.',
		'**Base 500,000:** more slow pairs, so the signal falls more slowly. At 8,000 about a quarter of it is still there.',
	],
	draw: (s) => {
		const X = (g: number) => rd(100 + (Math.log10(g) / LOGMAX) * 820);
		return (
			<>
				<Line p={[100, 330, 930, 330]} />
				<Line p={[100, 24, 100, 350]} />
				{[0, 0.2, 0.4, 0.6, 0.8, 1].map((v) => (
					<T key={v} x={90} y={rd(330 - v * 290)} a="end" c="muted" size={12.5}>{v.toFixed(1)}</T>
				))}
				{[1, 10, 100, 1000, 8000, 32000].map((g) => (
					<T key={g} x={X(g)} y={364} c="muted" size={12.5}>{num(g)}</T>
				))}
				<T x={510} y={392} c="muted" size={13}>gap between the two tokens</T>
				<T x={36} y={186} rot={-90} c="muted" size={13}>part of the score that is left</T>
				<circle cx={100} cy={45} r={6} fill={hue('violet')} />
				<Curve pts={M10} c="blue" w={3.4} on={s >= 1} slow />
				<Curve pts={M500} c="orange" w={3.4} on={s >= 2} slow />
				<Line p={[X(5000), 324, X(5000), 338]} c="blue" w={2.4} o={s >= 1} />
				<G o={s >= 1} d={1}>
					<T x={370} y={290} c="blue" b size={16}>base 10,000</T>
					<T x={X(5000) - 6} y={345} a="end" c="blue" size={13}>nothing left at about 5,000</T>
				</G>
				<G o={s >= 2} d={1}>
					<T x={740} y={160} c="orange" b size={16}>base 500,000</T>
				</G>
			</>
		);
	},
};

/* 9 ── RULER ────────────────────────────────────────────────────────────── */
const ruler: Scene = {
	w: 960,
	h: 410,
	dur: 3.8,
	caps: [
		'RULER: the average score over 13 tasks. The dashed line, the score of Llama 2 7B at 4K tokens, counts as "good enough".',
		'**Gemini 1.5 Pro** stays near 96% up to 128K',
		'**Llama 3.1 70B** claims 128K. It falls to 88% at 64K, and to 67% at 128K.',
		'**Qwen2 72B** also claims 128K. It is below the line at 64K already.',
	],
	draw: (s) => {
		const X = (i: number) => 90 + i * 140;
		const Y = (v: number) => rd(330 - (v - 50) * 6);
		const M: [string, number[], Hue][] = [['Gemini 1.5 Pro', [96.7, 95.8, 96, 95.9, 95.9, 94.4], 'green'], ['Llama 3.1 70B', [96.5, 95.8, 95.4, 94.8, 88.4, 66.6], 'blue'], ['Qwen2 72B', [96.9, 96.1, 94.9, 94.1, 79.8, 53.7], 'orange']];
		return (
			<>
				<Line p={[78, 330, 820, 330]} />
				<Line p={[78, 330, 78, 26]} />
				{[50, 60, 70, 80, 90, 100].map((v) => (
					<T key={v} x={68} y={Y(v)} a="end" c="muted" size={12.5}>{String(v)}</T>
				))}
				{['4K', '8K', '16K', '32K', '64K', '128K'].map((t, i) => (
					<T key={t} x={X(i)} y={348} c="muted" size={13}>{t}</T>
				))}
				<T x={440} y={382} c="muted" size={13}>length of the text</T>
				<T x={24} y={180} rot={-90} c="muted" size={13}>score (%), average of 13 tasks</T>
				<Line p={[78, Y(85.6), 820, Y(85.6)]} c="text" dash w={1.8} />
				<T x={92} y={Y(85.6) + 16} a="start" size={13}>good enough: above this line</T>
				{M.map(([n, v, c], k) => (
					<g key={n}>
						<Curve pts={v.map((a, i) => [X(i), Y(a)])} c={c} w={3.2} on={s >= k + 1} slow />
						<G o={s >= k + 1} d={1}>
							{v.map((a, i) => (
								<circle key={i} cx={X(i)} cy={Y(a)} r={5} fill={hue(c)} />
							))}
							<T x={X(5) + 14} y={Y(v[5])} a="start" c={c} b size={14}>{n}</T>
						</G>
					</g>
				))}
			</>
		);
	},
};

const scenes = { seenAndNew, squeeze, crowds, speedKept, realHead, dynamicNtk, yarnHead, matchFar, ruler };

export default function Lesson8({ scene, ...rest }: FigureProps & { scene: keyof typeof scenes }) {
	return <FigurePlayer scene={scenes[scene]} {...rest} />;
}
