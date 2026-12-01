import { useRef, useState } from 'react';

/**
 * 2-D vector playground with three modes:
 *  - similarity: drag a and b; read dot product, cosine, Euclidean distance (raw or L2-normalised)
 *  - dora: a pretrained weight column W₀, a low-rank update ΔV, and DoRA's split into magnitude m and direction
 *  - rope: rotate q and k by their positions; the score depends only on the offset m − n
 */
type Mode = 'similarity' | 'dora' | 'rope';
interface Props {
	mode: Mode;
	caption?: string;
	title?: string;
}
type V = [number, number];

const S = 320;
const C = S / 2;
const U = 55; // pixels per unit
const toPx = (v: V): V => [C + v[0] * U, C - v[1] * U];
const fromPx = (x: number, y: number): V => [(x - C) / U, (C - y) / U];
const dot = (a: V, b: V) => a[0] * b[0] + a[1] * b[1];
const norm = (a: V) => Math.hypot(a[0], a[1]);
const add = (a: V, b: V): V => [a[0] + b[0], a[1] + b[1]];
const scale = (a: V, s: number): V => [a[0] * s, a[1] * s];
const rot = (a: V, t: number): V => [a[0] * Math.cos(t) - a[1] * Math.sin(t), a[0] * Math.sin(t) + a[1] * Math.cos(t)];
const f = (x: number, d = 3) => (Number.isFinite(x) ? Number(x.toFixed(d)).toString() : '—');

function Arrow({ v, from = [0, 0], cls, label }: { v: V; from?: V; cls: string; label?: string }) {
	const [x1, y1] = toPx(from);
	const [x2, y2] = toPx(add(from, v));
	const ang = Math.atan2(y2 - y1, x2 - x1);
	const h = 9;
	return (
		<g className={`vp-arrow ${cls}`}>
			<line x1={x1} y1={y1} x2={x2} y2={y2} />
			<path d={`M${x2},${y2} L${x2 - h * Math.cos(ang - 0.4)},${y2 - h * Math.sin(ang - 0.4)} L${x2 - h * Math.cos(ang + 0.4)},${y2 - h * Math.sin(ang + 0.4)} Z`} />
			{label && (
				<text x={x2 + 8 * Math.cos(ang)} y={y2 + 8 * Math.sin(ang) + 4} className="vp-label">
					{label}
				</text>
			)}
		</g>
	);
}

function Axes() {
	return (
		<g className="vp-axes">
			{[-2, -1, 1, 2].map((k) => (
				<circle key={k} cx={C} cy={C} r={Math.abs(k) * U} className="vp-ring" />
			))}
			<line x1={0} x2={S} y1={C} y2={C} />
			<line y1={0} y2={S} x1={C} x2={C} />
		</g>
	);
}

function useDrag(onMove: (v: V) => void) {
	const svg = useRef<SVGSVGElement>(null);
	const handler = (e: React.PointerEvent) => {
		const r = svg.current!.getBoundingClientRect();
		const v = fromPx(((e.clientX - r.left) / r.width) * S, ((e.clientY - r.top) / r.height) * S);
		const len = norm(v);
		onMove(len > 2.8 ? scale(v, 2.8 / len) : v);
	};
	return { svg, handler };
}

function Similarity() {
	const [a, setA] = useState<V>([1.6, 0.6]);
	const [b, setB] = useState<V>([0.7, 1.4]);
	const [normalise, setNormalise] = useState(false);
	const [drag, setDrag] = useState<'a' | 'b' | null>(null);
	const { svg, handler } = useDrag((v) => (drag === 'a' ? setA(v) : drag === 'b' ? setB(v) : null));
	const A = normalise ? scale(a, 1 / norm(a)) : a;
	const B = normalise ? scale(b, 1 / norm(b)) : b;
	return (
		<>
			<label className="toggle">
				<input type="checkbox" checked={normalise} onChange={(e) => setNormalise(e.target.checked)} />
				<span className="toggle-ui" aria-hidden="true" />
				L2-normalise both vectors first
			</label>
			<div className="vp-row">
				<svg
					ref={svg}
					viewBox={`0 0 ${S} ${S}`}
					className="vp-svg"
					onPointerMove={(e) => drag && handler(e)}
					onPointerUp={() => setDrag(null)}
					onPointerLeave={() => setDrag(null)}
					role="img"
					aria-label="Two draggable vectors a and b"
				>
					<Axes />
					<line x1={toPx(A)[0]} y1={toPx(A)[1]} x2={toPx(B)[0]} y2={toPx(B)[1]} className="vp-dist" />
					<Arrow v={A} cls="vp-a" label="a" />
					<Arrow v={B} cls="vp-b" label="b" />
					{!normalise && (
						<>
							<circle cx={toPx(a)[0]} cy={toPx(a)[1]} r={11} className="vp-handle" onPointerDown={() => setDrag('a')} />
							<circle cx={toPx(b)[0]} cy={toPx(b)[1]} r={11} className="vp-handle" onPointerDown={() => setDrag('b')} />
						</>
					)}
				</svg>
				<dl className="calc-outputs vp-out">
					<div>
						<dt>Dot product a·b</dt>
						<dd className="num">{f(dot(A, B))}</dd>
					</div>
					<div>
						<dt>Cosine similarity</dt>
						<dd className="num">{f(dot(A, B) / (norm(A) * norm(B)))}</dd>
					</div>
					<div>
						<dt>Euclidean distance</dt>
						<dd className="num">{f(norm(add(A, scale(B, -1))))}</dd>
					</div>
					<div>
						<dt>‖a‖, ‖b‖</dt>
						<dd className="num">
							{f(norm(A), 2)}, {f(norm(B), 2)}
						</dd>
					</div>
					{normalise && (
						<div>
							<dt>Check: ‖a−b‖² = 2 − 2·cos</dt>
							<dd className="num">
								{f(norm(add(A, scale(B, -1))) ** 2)} = {f(2 - 2 * dot(A, B))}
							</dd>
						</div>
					)}
				</dl>
			</div>
			{!normalise && <p className="pr-muted">Drag the round handles at the tips of a and b.</p>}
		</>
	);
}

function Dora() {
	const W0: V = [1.8, 0.5];
	const [dirDelta, setDirDelta] = useState(0.35); // rotation of the direction, radians
	const [m, setM] = useState(norm(W0));
	const [lora, setLora] = useState(0.8); // size of a LoRA-style additive update
	const dir = rot(scale(W0, 1 / norm(W0)), dirDelta);
	const dora = scale(dir, m);
	// Plain LoRA: W0 + ΔW, where ΔW is one fixed update direction; magnitude and angle move together.
	const loraUpdate: V = scale([-0.25, 1], lora);
	const loraW = add(W0, loraUpdate);
	return (
		<>
			<div className="calc-inputs">
				<label className="field field-range">
					<span className="field-label">
						DoRA direction change <span className="num">{f((dirDelta * 180) / Math.PI, 1)}°</span>
					</span>
					<input type="range" min={-0.8} max={0.8} step={0.01} value={dirDelta} onChange={(e) => setDirDelta(Number(e.target.value))} />
				</label>
				<label className="field field-range">
					<span className="field-label">
						DoRA magnitude m <span className="num">{f(m, 2)}</span>
					</span>
					<input type="range" min={0.5} max={2.6} step={0.01} value={m} onChange={(e) => setM(Number(e.target.value))} />
				</label>
				<label className="field field-range">
					<span className="field-label">
						LoRA update size <span className="num">{f(lora, 2)}</span>
					</span>
					<input type="range" min={0} max={1.6} step={0.01} value={lora} onChange={(e) => setLora(Number(e.target.value))} />
				</label>
			</div>
			<div className="vp-row">
				<svg viewBox={`0 0 ${S} ${S}`} className="vp-svg" role="img" aria-label="Pretrained column, LoRA update and DoRA update">
					<Axes />
					<Arrow v={W0} cls="vp-base" label="W₀" />
					<Arrow v={loraUpdate} from={W0} cls="vp-delta" />
					<Arrow v={loraW} cls="vp-b" label="LoRA" />
					<Arrow v={dora} cls="vp-a" label="DoRA" />
				</svg>
				<dl className="calc-outputs vp-out">
					<div>
						<dt>LoRA: magnitude change</dt>
						<dd className="num">{f(norm(loraW) - norm(W0), 2)}</dd>
					</div>
					<div>
						<dt>LoRA: direction change</dt>
						<dd className="num">{f((Math.acos(dot(loraW, W0) / (norm(loraW) * norm(W0))) * 180) / Math.PI, 1)}°</dd>
					</div>
					<div>
						<dt>DoRA: magnitude change</dt>
						<dd className="num">{f(m - norm(W0), 2)}</dd>
					</div>
					<div>
						<dt>DoRA: direction change</dt>
						<dd className="num">{f((Math.abs(dirDelta) * 180) / Math.PI, 1)}°</dd>
					</div>
				</dl>
			</div>
			<p className="pr-muted">
				With LoRA one slider moves magnitude and direction together, in a fixed ratio. DoRA gives each its own knob. Full fine-tuning tends to make
				small, independent changes to both, and DoRA can copy that pattern.
			</p>
		</>
	);
}

function Rope() {
	const q0: V = [1.6, 0.4];
	const k0: V = [1.2, 1.1];
	const [m, setM] = useState(3);
	const [n, setN] = useState(1);
	const [theta, setTheta] = useState(0.35);
	const q = rot(q0, m * theta);
	const k = rot(k0, n * theta);
	return (
		<>
			<div className="calc-inputs">
				<label className="field field-range">
					<span className="field-label">
						Query position m <span className="num">{m}</span>
					</span>
					<input type="range" min={0} max={20} value={m} onChange={(e) => setM(Number(e.target.value))} />
				</label>
				<label className="field field-range">
					<span className="field-label">
						Key position n <span className="num">{n}</span>
					</span>
					<input type="range" min={0} max={20} value={n} onChange={(e) => setN(Number(e.target.value))} />
				</label>
				<label className="field field-range">
					<span className="field-label">
						Frequency θ (rad / position) <span className="num">{f(theta, 2)}</span>
					</span>
					<input type="range" min={0.02} max={1.2} step={0.01} value={theta} onChange={(e) => setTheta(Number(e.target.value))} />
				</label>
			</div>
			<div className="vp-row">
				<svg viewBox={`0 0 ${S} ${S}`} className="vp-svg" role="img" aria-label="Rotated query and key vectors">
					<Axes />
					<Arrow v={q0} cls="vp-ghost" />
					<Arrow v={k0} cls="vp-ghost" />
					<Arrow v={q} cls="vp-a" label={`q·R(${m}θ)`} />
					<Arrow v={k} cls="vp-b" label={`k·R(${n}θ)`} />
				</svg>
				<dl className="calc-outputs vp-out">
					<div>
						<dt>Offset m − n</dt>
						<dd className="num">{m - n}</dd>
					</div>
					<div className="is-main">
						<dt>Score q′·k′</dt>
						<dd className="num">{f(dot(q, k))}</dd>
					</div>
					<div>
						<dt>Same offset from 0: R((m−n)θ)q · k</dt>
						<dd className="num">{f(dot(rot(q0, (m - n) * theta), k0))}</dd>
					</div>
				</dl>
			</div>
			<p className="pr-muted">Move both positions by the same amount: the score does not change. Only the offset m − n matters.</p>
		</>
	);
}

export default function VectorPlay({ mode, caption, title }: Props) {
	return (
		<figure className="viz vectorplay not-content">
			{title && <figcaption className="viz-title">{title}</figcaption>}
			{mode === 'similarity' ? <Similarity /> : mode === 'dora' ? <Dora /> : <Rope />}
			{caption && <p className="viz-caption">{caption}</p>}
		</figure>
	);
}
