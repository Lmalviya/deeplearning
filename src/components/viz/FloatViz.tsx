import { useState } from 'react';

/**
 * Float format explorer: type a number, see how FP32, FP16 and BF16 store it
 * (sign / exponent / mantissa bits, stored value, error, overflow/underflow),
 * and watch a small weight update vanish in 16-bit formats.
 */
const f32 = new Float32Array(1);
const u32 = new Uint32Array(f32.buffer);

function bitsFP32(x: number): number {
	f32[0] = x;
	return u32[0];
}
function fromBitsFP32(b: number): number {
	u32[0] = b >>> 0;
	return f32[0];
}
/** Round FP32 to BF16 (round to nearest even), return [bits16, value]. */
function toBF16(x: number): [number, number] {
	const b = bitsFP32(x);
	if (Number.isNaN(x)) return [0x7fc0, NaN];
	const lsb = (b >>> 16) & 1;
	const rounded = (b + 0x7fff + lsb) >>> 16;
	return [rounded & 0xffff, fromBitsFP32((rounded & 0xffff) << 16)];
}
/** Convert to IEEE half precision with round-to-nearest-even, return [bits16, value]. */
function toFP16(x: number): [number, number] {
	if (Number.isNaN(x)) return [0x7e00, NaN];
	const sign = x < 0 || Object.is(x, -0) ? 1 : 0;
	let a = Math.abs(x);
	if (a >= 65520) return [(sign << 15) | 0x7c00, sign ? -Infinity : Infinity];
	if (a < 2 ** -25) return [sign << 15, sign ? -0 : 0];
	let exp = Math.floor(Math.log2(a));
	let bits: number;
	if (exp < -14) {
		// subnormal: value = m * 2^-24
		const m = Math.round(a / 2 ** -24);
		bits = (sign << 15) | m;
	} else {
		let mant = a / 2 ** exp - 1;
		let m = Math.round(mant * 1024);
		if (m === 1024) {
			m = 0;
			exp += 1;
		}
		if (exp > 15) return [(sign << 15) | 0x7c00, sign ? -Infinity : Infinity];
		bits = (sign << 15) | ((exp + 15) << 10) | m;
	}
	return [bits, decodeFP16(bits)];
	function decodeFP16(b: number) {
		const s = b >> 15 ? -1 : 1;
		const e = (b >> 10) & 0x1f;
		const f = b & 0x3ff;
		if (e === 0) return s * f * 2 ** -24;
		if (e === 31) return f ? NaN : s * Infinity;
		return s * (1 + f / 1024) * 2 ** (e - 15);
	}
}

interface Fmt {
	name: string;
	exp: number;
	man: number;
	encode: (x: number) => [number, number];
}
const FORMATS: Fmt[] = [
	{ name: 'FP32', exp: 8, man: 23, encode: (x) => [bitsFP32(x), Math.fround(x)] },
	{ name: 'FP16', exp: 5, man: 10, encode: toFP16 },
	{ name: 'BF16', exp: 8, man: 7, encode: toBF16 },
];

function Bits({ bits, f }: { bits: number; f: Fmt }) {
	const total = 1 + f.exp + f.man;
	const s = (bits >>> 0).toString(2).padStart(total, '0').slice(-total);
	return (
		<span className="fv-bits" aria-label={`${f.name} bits ${s}`}>
			{s.split('').map((c, i) => (
				<i key={i} className={i === 0 ? 'fv-s' : i <= f.exp ? 'fv-e' : 'fv-m'}>
					{c}
				</i>
			))}
		</span>
	);
}

const fmtNum = (v: number) =>
	!Number.isFinite(v) ? (Number.isNaN(v) ? 'NaN' : v > 0 ? '+Inf' : '−Inf') : Math.abs(v) !== 0 && (Math.abs(v) < 1e-4 || Math.abs(v) >= 1e6) ? v.toExponential(6) : v.toPrecision(8);

export default function FloatViz({ caption }: { caption?: string }) {
	const [raw, setRaw] = useState('0.1');
	const [w, setW] = useState('0.842531');
	const [upd, setUpd] = useState('0.0000012');
	const x = Number(raw);
	const wn = Number(w);
	const un = Number(upd);
	return (
		<figure className="viz floatviz not-content">
			<p className="viz-title">How each format stores a number</p>
			<div className="chip-group" role="group" aria-label="Examples">
				{['0.1', '3.14159265', '70000', '0.00001', '1e-6', '1e-8', '1e39'].map((v) => (
					<button key={v} type="button" className="chip" aria-pressed={raw === v} onClick={() => setRaw(v)}>
						{v}
					</button>
				))}
			</div>
			<label className="field">
				<span className="field-label">Number</span>
				<input type="text" value={raw} onChange={(e) => setRaw(e.target.value)} inputMode="decimal" />
			</label>
			<div className="fv-table" role="table" aria-label="Encodings">
				{FORMATS.map((f) => {
					const [bits, val] = Number.isFinite(x) ? f.encode(x) : [0, NaN];
					const rel = Number.isFinite(val) && x !== 0 ? Math.abs(val - x) / Math.abs(x) : null;
					const status = !Number.isFinite(val) ? 'overflow → Inf' : val === 0 && x !== 0 ? 'underflow → 0' : rel !== null && rel > 0.01 ? 'large rounding error' : 'ok';
					return (
						<div key={f.name} className="fv-row" role="row">
							<strong role="cell">{f.name}</strong>
							<span role="cell">
								<Bits bits={bits} f={f} />
							</span>
							<span role="cell" className="num">
								{fmtNum(val)}
							</span>
							<span role="cell" className={`fv-status is-${status === 'ok' ? 'ok' : 'bad'}`}>
								{rel !== null ? `error ${(rel * 100).toPrecision(2)}%` : ''} {status !== 'ok' ? `· ${status}` : ''}
							</span>
						</div>
					);
				})}
			</div>
			<p className="fv-legend">
				<i className="fv-s" /> sign <i className="fv-e" /> exponent (range) <i className="fv-m" /> mantissa (precision)
			</p>

			<p className="viz-title">Does a small weight update survive?</p>
			<div className="calc-inputs">
				<label className="field">
					<span className="field-label">Weight w</span>
					<input type="text" value={w} onChange={(e) => setW(e.target.value)} inputMode="decimal" />
				</label>
				<label className="field">
					<span className="field-label">Update lr × gradient</span>
					<input type="text" value={upd} onChange={(e) => setUpd(e.target.value)} inputMode="decimal" />
				</label>
			</div>
			<dl className="calc-outputs">
				{FORMATS.map((f) => {
					const before = f.encode(wn)[1];
					const after = f.encode(before + un)[1];
					const lost = after === before && un !== 0;
					return (
						<div key={f.name} className={lost ? '' : 'is-main'}>
							<dt>{f.name}: w + update</dt>
							<dd className="num">{fmtNum(after)}</dd>
							<span className="calc-note">{lost ? 'update rounded away — the weight never changes' : `changed by ${fmtNum(after - before)}`}</span>
						</div>
					);
				})}
			</dl>
			{caption && <p className="viz-caption">{caption}</p>}
		</figure>
	);
}
