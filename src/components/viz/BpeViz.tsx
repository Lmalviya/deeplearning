import { useMemo, useState } from 'react';

/**
 * Train BPE on a tiny corpus, one merge at a time. Edit the corpus
 * ("word count" per line), move the merge slider, and tokenise a test word
 * with the learned merges applied in order.
 */
type Vocab = { symbols: string[]; count: number }[];

function parse(text: string, end: boolean): Vocab {
	return text
		.split('\n')
		.map((l) => l.trim().split(/\s+/))
		.filter((p) => p[0])
		.map(([w, c]) => ({ symbols: end ? [...w, '</w>'] : [...w], count: Math.max(1, Number(c) || 1) }));
}

function countPairs(v: Vocab) {
	const m = new Map<string, number>();
	for (const { symbols, count } of v)
		for (let i = 0; i < symbols.length - 1; i++) {
			const k = symbols[i] + '\u0000' + symbols[i + 1];
			m.set(k, (m.get(k) ?? 0) + count);
		}
	return m;
}

function applyMerge(symbols: string[], a: string, b: string) {
	const out: string[] = [];
	for (let i = 0; i < symbols.length; i++) {
		if (i < symbols.length - 1 && symbols[i] === a && symbols[i + 1] === b) {
			out.push(a + b);
			i++;
		} else out.push(symbols[i]);
	}
	return out;
}

export default function BpeViz({ initialCorpus, initialTest = 'hugs', maxMerges = 15 }: { initialCorpus?: string; initialTest?: string; maxMerges?: number }) {
	const [endMarker, setEndMarker] = useState(false);
	const [text, setText] = useState(initialCorpus ?? 'hug 10\npug 5\npun 12\nbun 4\nhugs 5');
	const [k, setK] = useState(3);
	const [test, setTest] = useState(initialTest);

	const { merges, states } = useMemo(() => {
		let v = parse(text, endMarker);
		const merges: { a: string; b: string; freq: number }[] = [];
		const states: Vocab[] = [v];
		for (let s = 0; s < maxMerges; s++) {
			const pairs = countPairs(v);
			if (!pairs.size) break;
			let best = '';
			let bf = -1;
			for (const [p, f] of pairs) if (f > bf) {
				best = p;
				bf = f;
			}
			const [a, b] = best.split('\u0000');
			merges.push({ a, b, freq: bf });
			v = v.map((w) => ({ ...w, symbols: applyMerge(w.symbols, a, b) }));
			states.push(v);
		}
		return { merges, states };
	}, [text, maxMerges, endMarker]);

	const kk = Math.min(k, merges.length);
	const cur = states[kk];
	const vocab = new Set<string>();
	states[0].forEach((w) => w.symbols.forEach((s) => vocab.add(s)));
	merges.slice(0, kk).forEach((m) => vocab.add(m.a + m.b));
	let testToks = endMarker ? [...test, '</w>'] : [...test];
	for (const m of merges.slice(0, kk)) testToks = applyMerge(testToks, m.a, m.b);

	return (
		<figure className="viz bpeviz not-content">
			<p className="viz-title">Train BPE one merge at a time</p>
			<div className="bpe-cols">
				<label className="field">
					<span className="field-label">Corpus (word count per line)</span>
					<textarea className="bpe-corpus" rows={6} value={text} onChange={(e) => setText(e.target.value)} />
				</label>
				<div className="bpe-right">
					<label className="field field-range">
						<span className="field-label">
							Merges learned <span className="num">{kk}</span>
						</span>
						<input type="range" min={0} max={merges.length} value={kk} onChange={(e) => setK(Number(e.target.value))} />
					</label>
					<label className="toggle">
						<input type="checkbox" checked={endMarker} onChange={(e) => setEndMarker(e.target.checked)} />
						<span className="toggle-ui" aria-hidden="true" />
						End-of-word marker &lt;/w&gt;
					</label>
					<ol className="bpe-merges">
						{merges.slice(0, kk).map((m, i) => (
							<li key={i} className={i === kk - 1 ? 'is-last' : undefined}>
								<code>{m.a}</code> + <code>{m.b}</code> → <code>{m.a + m.b}</code> <span className="num">({m.freq})</span>
							</li>
						))}
						{kk === 0 && <li className="pr-muted">Only characters so far.</li>}
					</ol>
				</div>
			</div>
			<div className="bpe-words">
				{cur.map((w, i) => (
					<div key={i} className="bpe-word">
						{w.symbols.map((s, j) => (
							<span key={j} className={`bpe-tok${s.length > 1 && s !== '</w>' ? ' is-merged' : ''}`}>
								{s}
							</span>
						))}
						<span className="num bpe-count">×{w.count}</span>
					</div>
				))}
			</div>
			<label className="field">
				<span className="field-label">Tokenise a new word with these merges (applied in the order learned)</span>
				<input type="text" value={test} onChange={(e) => setTest(e.target.value.replace(/\s/g, ''))} />
			</label>
			<p className="bpe-word">
				{testToks.map((s, j) => (
					<span key={j} className={`bpe-tok${s.length > 1 && s !== '</w>' ? ' is-merged' : ''}${!vocab.has(s) ? ' is-unk' : ''}`}>
						{s}
					</span>
				))}
				<span className="pr-muted"> {testToks.length} tokens · vocabulary size {vocab.size}</span>
			</p>
		</figure>
	);
}
