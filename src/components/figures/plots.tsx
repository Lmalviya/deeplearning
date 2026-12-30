/** Shapes for the position notes: turning hands, angles, curves and cells that empty. All angles are degrees, counter-clockwise from 3 o'clock. */
import type { ReactNode } from 'react';
import { hue, soft, T, type Hue } from './kit';

/** Rounded, so the server and the browser print the same numbers. */
export const rd = (n: number) => Math.round(n * 100) / 100;
export const DEG = 180 / Math.PI;
/** Point at angle `deg` and distance `r` from (x, y). */
export const at = (x: number, y: number, r: number, deg: number): [number, number] => [rd(x + r * Math.cos(deg / DEG)), rd(y - r * Math.sin(deg / DEG))];

/** Empty dial with light axes. */
export function Dial({ x, y, r, children }: { x: number; y: number; r: number; children?: ReactNode }) {
	const line = { stroke: 'var(--fn-border-strong)', strokeWidth: 1 };
	return (
		<g>
			<circle cx={x} cy={y} r={r} fill="var(--fn-surface)" {...line} strokeWidth={1.5} />
			<line x1={x - r - 6} y1={y} x2={x + r + 6} y2={y} {...line} strokeOpacity={0.6} />
			<line x1={x} y1={y - r - 6} x2={x} y2={y + r + 6} {...line} strokeOpacity={0.6} />
			{children}
		</g>
	);
}

/** Arrow from the centre of a dial. It really turns when `deg` changes; more than 360 makes full circles. */
export function Hand({ x, y, r, deg, c = 'blue', w = 3.2, o = 1, dash, dot, slow }: { x: number; y: number; r: number; deg: number; c?: Hue; w?: number; o?: number | boolean; dash?: boolean; dot?: boolean; slow?: boolean }) {
	const tip = x + r;
	return (
		<g className={`fk-rot${slow ? ' is-slow' : ''}`} style={{ transform: `rotate(${rd(-deg)}deg)`, transformOrigin: `${x}px ${y}px`, opacity: Number(o) }}>
			<line x1={x} y1={y} x2={dot ? tip : tip - 9} y2={y} stroke={hue(c)} strokeWidth={w} strokeDasharray={dash ? '7 5' : undefined} strokeLinecap="round" />
			{dot ? <circle cx={tip} cy={y} r={5.5} fill={hue(c)} /> : <path d={`M${tip} ${y} L${tip - 12} ${y - 5.5} L${tip - 12} ${y + 5.5} Z`} fill={hue(c)} />}
		</g>
	);
}

/** Arc or filled sector that starts at `from` and covers `len` degrees; its length animates. */
export function Arc({ x, y, r, from = 0, len, c = 'green', w = 3, fill, o = 1 }: { x: number; y: number; r: number; from?: number; len: number; c?: Hue; w?: number; fill?: boolean; o?: number | boolean }) {
	const rr = fill ? r / 2 : r;
	const l = Math.min(360, Math.max(0, len));
	return (
		<g className="fk-rot" style={{ transform: `rotate(${rd(-from)}deg)`, transformOrigin: `${x}px ${y}px`, opacity: Number(o) }}>
			<circle className="fk-arc" cx={x} cy={y} r={rr} fill="none" stroke={hue(c)} strokeOpacity={fill ? 0.42 : 1} strokeWidth={fill ? r : w} pathLength={360} style={{ strokeDasharray: `${rd(l)} 400` }} transform={`translate(0 ${2 * y}) scale(1 -1)`} />
		</g>
	);
}

/** Curve through points; draws itself when `on` becomes true. */
export function Curve({ pts, c = 'blue', w = 2.6, on = true, d = 0, slow, o = 1 }: { pts: [number, number][]; c?: Hue; w?: number; on?: boolean; d?: number; slow?: boolean; o?: number }) {
	return (
		<path
			className={`fk-line${slow ? ' is-slow' : ''}`}
			d={`M${pts.map(([a, b]) => `${rd(a)} ${rd(b)}`).join(' L')}`}
			fill="none"
			stroke={hue(c)}
			strokeWidth={w}
			strokeLinejoin="round"
			pathLength={1}
			style={{ strokeDashoffset: on ? 0 : 1, opacity: on ? o : 0, transitionDelay: on ? `${d}s` : '0s' }}
		/>
	);
}

export const sample = (a: number, b: number, n: number, f: (t: number) => [number, number]) => Array.from({ length: n + 1 }, (_, i) => f(a + ((b - a) * i) / n));

/** Outlined cell, filled from the bottom by `keep` (0 to 1). */
export function FillCell({ x, y, w, h, keep, c, d = 0, sw = 1.8, children, size = 14 }: { x: number; y: number; w: number; h: number; keep: number; c: Hue; d?: number; sw?: number; children?: string; size?: number }) {
	return (
		<g>
			<rect className="fk-grow" x={x} y={y} width={w} height={h} fill={hue(c)} fillOpacity={0.42} style={{ transformOrigin: `${x}px ${y + h}px`, transform: `scaleY(${rd(keep * 100) / 100})`, transitionDelay: `${d}s` }} />
			<rect x={x} y={y} width={w} height={h} fill="none" stroke={hue(c)} strokeWidth={sw} />
			{children && (
				<T x={x + w / 2} y={y + h / 2} size={size}>
					{children}
				</T>
			)}
		</g>
	);
}

export function Line({ p, c = 'grey', w = 1.4, dash, o = 1 }: { p: [number, number, number, number]; c?: Hue | 'text'; w?: number; dash?: boolean; o?: number | boolean }) {
	return <line className="fk-g" x1={p[0]} y1={p[1]} x2={p[2]} y2={p[3]} stroke={c === 'text' ? 'var(--fn-text)' : hue(c)} strokeWidth={w} strokeDasharray={dash ? '6 5' : undefined} style={{ opacity: Number(o) }} />;
}

/** Frame around something, for "look here". */
export function Frame({ x, y, w, h, c = 'red', o = 1, dash }: { x: number; y: number; w: number; h: number; c?: Hue; o?: number | boolean; dash?: boolean }) {
	return <rect className="fk-g" x={x} y={y} width={w} height={h} rx={3} fill="none" stroke={hue(c)} strokeWidth={2.8} strokeDasharray={dash ? '7 5' : undefined} style={{ opacity: Number(o) }} />;
}

/** One row of numbers with its own colours: hues per cell, strong or light. */
export function Row({ x, y, cw = 48, h = 32, vals, cs, strong, size = 14 }: { x: number; y: number; cw?: number; h?: number; vals: string[]; cs: Hue | Hue[]; strong?: (j: number) => boolean; size?: number }) {
	return (
		<g>
			{vals.map((v, j) => {
				const c = Array.isArray(cs) ? cs[j] : cs;
				return (
					<g key={j}>
						<rect className="fk-cell" x={x + j * cw} y={y} width={cw} height={h} fill={soft(c, !strong || strong(j) ? 32 : 7)} stroke={hue(c)} strokeWidth={1.5} />
						<T x={x + (j + 0.5) * cw} y={y + h / 2} size={size}>
							{v}
						</T>
					</g>
				);
			})}
		</g>
	);
}
