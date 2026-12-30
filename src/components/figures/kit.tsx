/**
 * Small SVG kit for the note animations. A scene is a pure function of the step
 * number; CSS transitions (figures.css) animate the change between two steps.
 */
import type { ReactNode } from 'react';

export type Hue = 'blue' | 'orange' | 'green' | 'violet' | 'red' | 'grey' | 'tan' | 'pink';

export interface Scene {
	w: number;
	h: number;
	/** One caption per step. Supports **bold**, *italic* and $math$. */
	caps: string[];
	/** Seconds each step stays on screen (one number, or one per step). */
	dur?: number | number[];
	draw: (s: number) => ReactNode;
}

export const hue = (c: Hue) => `var(--fig-${c})`;
export const soft = (c: Hue, pct = 16) => `color-mix(in oklab, var(--fig-${c}) ${pct}%, var(--fn-surface))`;

/** Group that fades to opacity `o`; `d` delays the change (seconds). */
export function G({ o = 1, d = 0, x = 0, y = 0, children }: { o?: number | boolean; d?: number; x?: number; y?: number; children: ReactNode }) {
	const v = Number(o);
	return (
		<g className="fk-g" style={{ opacity: v, transitionDelay: v ? `${d}s` : '0s', transform: `translate(${x}px, ${y}px)` }} aria-hidden={v === 0 ? true : undefined}>
			{children}
		</g>
	);
}

/** Mini math markup in any label: "W_Q", "α_{ij}", "W_K^⊤". `math` only switches to italic serif. */
function rich(src: string, size: number): ReactNode[] {
	const out: ReactNode[] = [];
	let shift = 0;
	let k = 0;
	for (const m of src.matchAll(/([_^])(\{[^}]*\}|.)|([^_^]+)/gu)) {
		if (m[3] !== undefined) {
			out.push(
				<tspan key={k++} dy={-shift}>
					{m[3]}
				</tspan>,
			);
			shift = 0;
		} else {
			const to = m[1] === '_' ? size * 0.26 : -size * 0.38;
			out.push(
				<tspan key={k++} dy={to - shift} fontSize={size * 0.7}>
					{m[2].replace(/^\{|\}$/g, '')}
				</tspan>,
			);
			shift = to;
		}
	}
	return out;
}

interface TextProps {
	x: number;
	y: number;
	children: string;
	c?: Hue | 'text' | 'muted';
	size?: number;
	b?: boolean;
	math?: boolean;
	a?: 'start' | 'middle' | 'end';
	rot?: number;
}

/** Text, vertically centred on y. "\n" starts a new line. */
export function T({ x, y, children, c = 'text', size = 15, b, math, a = 'middle', rot }: TextProps) {
	const lines = children.split('\n');
	const fill = c === 'text' ? 'var(--fn-text-strong)' : c === 'muted' ? 'var(--fn-muted)' : hue(c);
	const lh = size * 1.25;
	return (
		<g transform={rot ? `rotate(${rot} ${x} ${y})` : undefined}>
			{lines.map((l, i) => (
				<text
					key={i}
					x={x}
					y={y + size * 0.34 + (i - (lines.length - 1) / 2) * lh}
					textAnchor={a}
					fontSize={size}
					fontWeight={b ? 650 : 450}
					className={math ? 'fk-math' : undefined}
					fill={fill}
				>
					{/[_^]/.test(l) ? rich(l, size) : l}
				</text>
			))}
		</g>
	);
}

interface BoxProps {
	/** Centre of the box. */
	x: number;
	y: number;
	w: number;
	h: number;
	c?: Hue;
	children?: string;
	math?: boolean;
	size?: number;
	b?: boolean;
	/** Hatched "frozen" look. */
	frozen?: boolean;
	/** Draws attention to the box during the current step. */
	hot?: boolean;
	dash?: boolean;
	fill?: string;
}

export function Box({ x, y, w, h, c = 'grey', children, math, size = 16, b, frozen, hot, dash, fill }: BoxProps) {
	return (
		<g>
			<rect
				className={`fk-box${hot ? ' is-hot' : ''}`}
				x={x - w / 2}
				y={y - h / 2}
				width={w}
				height={h}
				rx={6}
				fill={fill ?? soft(c, frozen ? 26 : 15)}
				stroke={hue(c)}
				strokeWidth={frozen ? 3 : 1.8}
				strokeDasharray={dash ? '6 5' : undefined}
			/>
			{frozen && <rect x={x - w / 2} y={y - h / 2} width={w} height={h} rx={6} fill="url(#fk-hatch)" style={{ color: hue(c) }} />}
			{children && (
				<T x={x} y={y} math={math} size={size} b={b}>
					{children}
				</T>
			)}
		</g>
	);
}

interface ArrProps {
	/** [x1, y1, x2, y2] */
	p: [number, number, number, number];
	/** Sideways bend of the curve, in px (positive = left of the direction of travel). */
	bend?: number;
	c?: Hue;
	on?: boolean;
	w?: number;
	d?: number;
	dash?: boolean;
	/** A dot travels along the arrow while true; 'back' runs from head to tail. */
	flow?: boolean | 'back';
	head?: boolean;
	o?: number;
}

/** Rounded, so the server and the browser print the same path. */
const r2 = (n: number) => Math.round(n * 100) / 100;

/** Arrow that draws itself when `on` becomes true. */
export function Arr({ p, bend = 0, c = 'grey', on = true, w = 2, d = 0, dash, flow, head = true, o = 1 }: ArrProps) {
	const [x1, y1, x2, y2] = p;
	const len = Math.hypot(x2 - x1, y2 - y1) || 1;
	const mx = (x1 + x2) / 2 + ((y2 - y1) / len) * bend * 2;
	const my = (y1 + y2) / 2 - ((x2 - x1) / len) * bend * 2;
	const ang = Math.atan2(y2 - my, x2 - mx);
	const hs = 6 + w * 1.6;
	// Stop the line inside the head so a thick stroke does not poke through the tip.
	const ex = head ? x2 - Math.cos(ang) * hs * 0.8 : x2;
	const ey = head ? y2 - Math.sin(ang) * hs * 0.8 : y2;
	const path = `M${r2(x1)} ${r2(y1)} Q${r2(mx)} ${r2(my)} ${r2(ex)} ${r2(ey)}`;
	const wing = (s: number) => `${r2(x2 - Math.cos(ang + s * 0.45) * hs)} ${r2(y2 - Math.sin(ang + s * 0.45) * hs)}`;
	return (
		<g style={{ opacity: o }} className="fk-g">
			<path
				d={path}
				fill="none"
				stroke={hue(c)}
				strokeWidth={w}
				pathLength={dash ? undefined : 1}
				className={dash ? 'fk-dash' : 'fk-line'}
				style={dash ? { opacity: on ? 1 : 0, transitionDelay: on ? `${d}s` : '0s' } : { strokeDashoffset: on ? 0 : 1, opacity: on ? 1 : 0, transitionDelay: on ? `${d}s` : '0s' }}
			/>
			{head && <path d={`M${r2(x2)} ${r2(y2)} L${wing(1)} L${wing(-1)} Z`} fill={hue(c)} className="fk-head" style={{ opacity: on ? 1 : 0, transitionDelay: on ? `${d + 0.4}s` : '0s' }} />}
			{flow && on && <circle r={4 + w * 0.5} fill={hue(c)} className={`fk-flow${flow === 'back' ? ' is-back' : ''}`} style={{ offsetPath: `path("${path}")`, animationDelay: `${d + 0.5}s` }} />}
		</g>
	);
}

interface CellsProps {
	x: number;
	y: number;
	rows: number;
	cols: number;
	cw: number;
	ch?: number;
	gap?: number;
	c?: Hue;
	/** Text of a cell. */
	t?: (i: number, j: number) => string;
	/** Fill strength in percent. */
	v?: (i: number, j: number) => number;
	/** Colour of one cell, when it differs. */
	cc?: (i: number, j: number) => Hue;
	/** Opacity of a cell. */
	o?: (i: number, j: number) => number;
	/** Appearance delay of a cell, seconds. */
	d?: (i: number, j: number) => number;
	size?: number;
	b?: boolean;
}

/** Matrix drawn as cells; (x, y) is the top-left corner. */
export function Cells({ x, y, rows, cols, cw, ch = cw, gap = 2, c = 'blue', t, v, cc, o, d, size = 13, b }: CellsProps) {
	return (
		<g>
			{Array.from({ length: rows * cols }, (_, n) => {
				const i = Math.floor(n / cols);
				const j = n % cols;
				const op = o ? o(i, j) : 1;
				const col = cc ? cc(i, j) : c;
				return (
					<g key={n} className="fk-g" style={{ opacity: op, transitionDelay: op && d ? `${d(i, j)}s` : '0s' }}>
						<rect className="fk-cell" x={x + j * cw + gap / 2} y={y + i * ch + gap / 2} width={cw - gap} height={ch - gap} rx={2} fill={soft(col, v ? v(i, j) : 24)} stroke={hue(col)} strokeOpacity={0.45} />
						{t && (
							<T x={x + (j + 0.5) * cw} y={y + (i + 0.5) * ch} size={size} b={b}>
								{t(i, j)}
							</T>
						)}
					</g>
				);
			})}
		</g>
	);
}

/** Numbered circle. */
export function Num({ x, y, n, c = 'blue', hot }: { x: number; y: number; n: string; c?: Hue; hot?: boolean }) {
	return (
		<g>
			<circle className={`fk-box${hot ? ' is-hot' : ''}`} cx={x} cy={y} r={11} fill={hue(c)} />
			<text x={x} y={y + 4.5} textAnchor="middle" fontSize={13} fontWeight={700} fill="var(--fn-surface)">
				{n}
			</text>
		</g>
	);
}

interface MatProps extends Omit<CellsProps, 'x' | 'y' | 'cw' | 'ch'> {
	/** Centre of the matrix. */
	x: number;
	y: number;
	cw?: number;
	ch?: number;
	label?: string;
	/** Small text under the matrix, e.g. its shape. */
	sub?: string;
	/** Frame colour; false draws no frame. */
	frame?: Hue | false;
	hot?: boolean;
	ls?: number;
}

/** Labelled matrix, centred on (x, y): cells in a frame, name above, shape below. */
export function Mat({ x, y, rows, cols, cw = 14, ch = cw, label, sub, frame, hot, ls = 15, c = 'blue', ...rest }: MatProps) {
	const w = cols * cw;
	const h = rows * ch;
	const subLines = sub ? sub.split('\n').length : 0;
	return (
		<g>
			{frame !== false && <rect className={`fk-box${hot ? ' is-hot' : ''}`} x={x - w / 2 - 4} y={y - h / 2 - 4} width={w + 8} height={h + 8} rx={4} fill="var(--fn-surface)" stroke={hue(frame ?? c)} strokeWidth={1.8} />}
			<Cells x={x - w / 2} y={y - h / 2} rows={rows} cols={cols} cw={cw} ch={ch} c={c} {...rest} />
			{label && (
				<T x={x} y={y - h / 2 - 18} math size={ls}>
					{label}
				</T>
			)}
			{sub && (
				<T x={x} y={y + h / 2 + 8 + subLines * 7.5} c="muted" size={12}>
					{sub}
				</T>
			)}
		</g>
	);
}

/** Horizontal bar that grows from x to its width; vertical when `up` (then y is the base line). */
export function Bar({ x, y, w, h, c = 'blue', on = true, up, d = 0 }: { x: number; y: number; w: number; h: number; c?: Hue; on?: boolean; up?: boolean; d?: number }) {
	return (
		<rect
			className="fk-grow"
			x={x}
			y={up ? y - h : y}
			width={w}
			height={h}
			fill={hue(c)}
			style={{ transformOrigin: up ? `${x}px ${y}px` : `${x}px ${y}px`, transform: up ? `scaleY(${on ? 1 : 0})` : `scaleX(${on ? 1 : 0})`, transitionDelay: on ? `${d}s` : '0s' }}
		/>
	);
}

/** Rounded background panel; (x, y) is the top-left corner. */
export function Panel({ x, y, w, h, c = 'grey', dash, hot, fill }: { x: number; y: number; w: number; h: number; c?: Hue; dash?: boolean; hot?: boolean; fill?: string }) {
	return <rect className={`fk-box${hot ? ' is-hot' : ''}`} x={x} y={y} width={w} height={h} rx={8} fill={fill ?? soft(c, 6)} stroke={hue(c)} strokeOpacity={0.75} strokeWidth={1.5} strokeDasharray={dash ? '6 5' : undefined} />;
}
