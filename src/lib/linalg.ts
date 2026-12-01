/** Tiny, dependency-free matrix helpers for the in-browser visualizations. */
export type Matrix = number[][];

/** Deterministic PRNG so visualizations are stable between renders. */
export function mulberry32(seed: number): () => number {
	let a = seed >>> 0;
	return () => {
		a = (a + 0x6d2b79f5) >>> 0;
		let t = a;
		t = Math.imul(t ^ (t >>> 15), t | 1);
		t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	};
}

export function hashString(s: string): number {
	let h = 2166136261;
	for (let i = 0; i < s.length; i++) {
		h ^= s.charCodeAt(i);
		h = Math.imul(h, 16777619);
	}
	return h >>> 0;
}

export function gaussian(rand: () => number): number {
	const u = Math.max(rand(), 1e-12);
	const v = rand();
	return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

export function randomMatrix(rows: number, cols: number, rand: () => number, scale = 1): Matrix {
	return Array.from({ length: rows }, () => Array.from({ length: cols }, () => gaussian(rand) * scale));
}

export function matmul(a: Matrix, b: Matrix): Matrix {
	const n = a.length;
	const m = b[0].length;
	const k = b.length;
	const out: Matrix = Array.from({ length: n }, () => new Array(m).fill(0));
	for (let i = 0; i < n; i++)
		for (let p = 0; p < k; p++) {
			const aip = a[i][p];
			for (let j = 0; j < m; j++) out[i][j] += aip * b[p][j];
		}
	return out;
}

export function transpose(a: Matrix): Matrix {
	return a[0].map((_, j) => a.map((row) => row[j]));
}

export function scale(a: Matrix, s: number): Matrix {
	return a.map((row) => row.map((x) => x * s));
}

/** Numerically stable softmax of one vector; -Infinity entries get weight 0. */
export function softmax(xs: number[], temperature = 1): number[] {
	const z = xs.map((x) => x / temperature);
	const max = Math.max(...z.filter(Number.isFinite));
	const e = z.map((x) => (Number.isFinite(x) ? Math.exp(x - max) : 0));
	const sum = e.reduce((s, x) => s + x, 0);
	return e.map((x) => x / sum);
}

export function softmaxRows(a: Matrix): Matrix {
	return a.map((row) => softmax(row));
}

export function entropy(p: number[]): number {
	return -p.reduce((s, x) => (x > 0 ? s + x * Math.log2(x) : s), 0);
}

export function fmt(x: number, digits = 2): string {
	if (!Number.isFinite(x)) return x < 0 ? '−∞' : '∞';
	const s = x.toFixed(digits);
	return s.startsWith('-') ? '−' + s.slice(1) : s;
}
