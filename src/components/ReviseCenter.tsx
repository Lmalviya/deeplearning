import { useEffect, useMemo, useRef, useState } from 'react';
import {
	SRS_EVENT,
	currentStreak,
	exportProgress,
	importProgress,
	isDue,
	loadStates,
	rate,
	weakness,
	type ItemState,
	type Rating,
} from '../lib/srs';
import { todayISO } from '../lib/revision';

interface Item {
	id: string;
	slug: string;
	url: string;
	title: string;
	area: string;
	areaLabel: string;
	topic: string;
	kind: 'recall' | 'grill' | 'breakit' | 'runit' | 'explain';
	promptHtml: string;
	answerHtml: string;
}

interface Props {
	src: string;
}

const KIND_LABEL: Record<Item['kind'], string> = {
	recall: 'Recall',
	grill: 'Grill',
	breakit: 'Break-it',
	runit: 'Run-it',
	explain: 'Explain-it',
};
const SESSION_SIZE = 15;
const SESSION_SECONDS = 15 * 60;

/**
 * Build a mixed queue: due items first, then weak ones, then a few new ones,
 * interleaved round-robin across topics so consecutive cards come from
 * different parts of the site (interleaving beats blocking for retention).
 */
export function buildSession(items: Item[], states: Record<string, ItemState>, today: string, size = SESSION_SIZE): Item[] {
	const due = items.filter((i) => isDue(states[i.id], today)).sort((a, b) => (states[a.id].due < states[b.id].due ? -1 : 1));
	const weak = items
		.filter((i) => states[i.id] && !isDue(states[i.id], today) && (weakness(states[i.id]) ?? 0) > 0.3)
		.sort((a, b) => (weakness(states[b.id]) ?? 0) - (weakness(states[a.id]) ?? 0));
	const fresh = items.filter((i) => !states[i.id] && i.kind !== 'runit' && i.kind !== 'explain');
	// Shuffle new items deterministically per day so each session differs.
	let seed = [...today].reduce((h, c) => (h * 31 + c.charCodeAt(0)) >>> 0, 7);
	const rnd = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32);
	const shuffled = fresh.map((x) => [rnd(), x] as const).sort((a, b) => a[0] - b[0]).map((x) => x[1]);

	const pool = [...due, ...weak, ...shuffled];
	const byTopic = new Map<string, Item[]>();
	for (const it of pool) {
		const k = `${it.area}/${it.topic}`;
		if (!byTopic.has(k)) byTopic.set(k, []);
		byTopic.get(k)!.push(it);
	}
	const queues = [...byTopic.values()];
	const out: Item[] = [];
	const seenPage = new Map<string, number>();
	while (out.length < size && queues.some((q) => q.length)) {
		for (const q of queues) {
			if (out.length >= size) break;
			const idx = q.findIndex((i) => (seenPage.get(i.slug) ?? 0) < 2);
			if (idx === -1) {
				q.length = 0;
				continue;
			}
			const [it] = q.splice(idx, 1);
			seenPage.set(it.slug, (seenPage.get(it.slug) ?? 0) + 1);
			out.push(it);
		}
	}
	return out;
}

function useStates() {
	const [states, setStates] = useState<Record<string, ItemState>>({});
	useEffect(() => {
		setStates(loadStates());
		const on = () => setStates(loadStates());
		window.addEventListener(SRS_EVENT, on);
		window.addEventListener('storage', on);
		return () => {
			window.removeEventListener(SRS_EVENT, on);
			window.removeEventListener('storage', on);
		};
	}, []);
	return states;
}

function Session({ queue, onExit }: { queue: Item[]; onExit: () => void }) {
	const [pos, setPos] = useState(0);
	const [shown, setShown] = useState(false);
	const [draft, setDraft] = useState('');
	const [left, setLeft] = useState(SESSION_SECONDS);
	const [tally, setTally] = useState<Record<Rating, number>>({ got: 0, shaky: 0, forgot: 0 });
	const done = pos >= queue.length;
	useEffect(() => {
		if (done) return;
		const t = window.setInterval(() => setLeft((l) => Math.max(0, l - 1)), 1000);
		return () => window.clearInterval(t);
	}, [done]);
	const item = queue[pos];
	const topics = new Set(queue.map((q) => `${q.area}/${q.topic}`)).size;

	function answer(r: Rating) {
		rate(item.id, r);
		setTally((t) => ({ ...t, [r]: t[r] + 1 }));
		setShown(false);
		setDraft('');
		setPos((p) => p + 1);
	}

	return (
		<div className="session" data-testid="session">
			<div className="session-top">
				<span>
					Card {Math.min(pos + 1, queue.length)} of {queue.length} · {topics} topics mixed
				</span>
				<span className="session-clock" aria-label="Time left in session">
					{Math.floor(left / 60)}:{String(left % 60).padStart(2, '0')}
				</span>
				<button type="button" className="btn btn-ghost" onClick={onExit}>
					End session
				</button>
			</div>
			<div className="session-bar" aria-hidden="true">
				<span style={{ width: `${(pos / queue.length) * 100}%` }} />
			</div>
			{done ? (
				<div className="pr-card session-done">
					<h3>Session complete</h3>
					<p>
						Got it {tally.got} · Shaky {tally.shaky} · Forgot {tally.forgot}. Shaky and forgotten cards come back in 3 days and 1 day.
					</p>
					<button type="button" className="btn btn-primary" onClick={onExit}>
						Back to overview
					</button>
				</div>
			) : (
				<div className="pr-card">
					<div className="session-meta">
						<span className="chip">{item.areaLabel}</span>
						<span className="chip chip-quiet">{KIND_LABEL[item.kind]}</span>
						<a href={item.url} className="session-page no-preview">
							{item.title}
						</a>
					</div>
					<div className="pr-prompt" dangerouslySetInnerHTML={{ __html: item.promptHtml }} />
					<label className="pr-draft">
						<span className="sr-only">Your answer</span>
						<textarea rows={3} value={draft} placeholder="Type your answer before revealing…" onChange={(e) => setDraft(e.target.value)} />
					</label>
					{!shown ? (
						<button type="button" className="btn btn-primary" onClick={() => setShown(true)}>
							Reveal answer
						</button>
					) : (
						<>
							<div className="pr-answer">
								<span className="pr-answer-label">Answer</span>
								<div dangerouslySetInnerHTML={{ __html: item.answerHtml }} />
							</div>
							<div className="pr-rate" role="group" aria-label="How well did you know it?">
								<button type="button" className="btn pr-rate-got" onClick={() => answer('got')}>
									Got it
								</button>
								<button type="button" className="btn pr-rate-shaky" onClick={() => answer('shaky')}>
									Shaky
								</button>
								<button type="button" className="btn pr-rate-forgot" onClick={() => answer('forgot')}>
									Forgot
								</button>
							</div>
						</>
					)}
				</div>
			)}
		</div>
	);
}

export default function ReviseCenter({ src }: Props) {
	const [items, setItems] = useState<Item[] | null>(null);
	const [error, setError] = useState<string | null>(null);
	const [session, setSession] = useState<Item[] | null>(null);
	const [msg, setMsg] = useState<string | null>(null);
	const states = useStates();
	const [today, setToday] = useState<string>('');
	const fileRef = useRef<HTMLInputElement>(null);

	useEffect(() => {
		setToday(todayISO());
		fetch(src)
			.then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
			.then(setItems)
			.catch((e) => setError(`Could not load practice items (${e.message}).`));
	}, [src]);

	const stats = useMemo(() => {
		if (!items || !today) return null;
		const due = items.filter((i) => isDue(states[i.id], today));
		const seen = items.filter((i) => states[i.id]);
		const perPage = new Map<string, { title: string; url: string; area: string; sum: number; n: number }>();
		for (const i of seen) {
			const w = weakness(states[i.id]) ?? 0;
			const p = perPage.get(i.slug) ?? { title: i.title, url: i.url, area: i.areaLabel, sum: 0, n: 0 };
			p.sum += w;
			p.n++;
			perPage.set(i.slug, p);
		}
		const weakest = [...perPage.values()]
			.map((p) => ({ ...p, score: p.sum / p.n }))
			.filter((p) => p.score > 0)
			.sort((a, b) => b.score - a.score)
			.slice(0, 6);
		const dueByPage = new Map<string, { title: string; url: string; area: string; n: number }>();
		for (const i of due) {
			const p = dueByPage.get(i.slug) ?? { title: i.title, url: i.url, area: i.areaLabel, n: 0 };
			p.n++;
			dueByPage.set(i.slug, p);
		}
		return { due, seen, weakest, dueByPage: [...dueByPage.values()].sort((a, b) => b.n - a.n), streak: currentStreak(today) };
	}, [items, states, today]);

	function download() {
		const blob = new Blob([JSON.stringify(exportProgress(), null, 2)], { type: 'application/json' });
		const a = document.createElement('a');
		a.href = URL.createObjectURL(blob);
		a.download = `field-notes-progress-${todayISO()}.json`;
		a.click();
		URL.revokeObjectURL(a.href);
		setMsg('Progress exported.');
	}
	async function upload(f: File) {
		try {
			const r = importProgress(JSON.parse(await f.text()));
			setMsg(`Imported ${r.items} review record${r.items === 1 ? '' : 's'} (${r.keys} keys). Newer reviews were kept.`);
		} catch (e) {
			setMsg(`Import failed: ${(e as Error).message}`);
		}
	}

	if (error) return <p className="conn-empty">{error}</p>;
	if (!items || !stats) return <p className="conn-empty">Loading practice items…</p>;
	if (session) return <Session queue={session} onExit={() => setSession(null)} />;

	const preview = buildSession(items, states, today);
	const previewTopics = new Set(preview.map((p) => `${p.area}/${p.topic}`)).size;

	return (
		<div className="revise-center not-content">
			<div className="rc-stats">
				<div>
					<b>{stats.due.length}</b>
					<span>due today</span>
				</div>
				<div>
					<b>{stats.streak}</b>
					<span>day streak</span>
				</div>
				<div>
					<b>{stats.seen.length}</b>
					<span>of {items.length} items practised</span>
				</div>
			</div>
			<div className="rc-start">
				<button type="button" className="btn btn-primary btn-lg" onClick={() => setSession(buildSession(items, loadStates(), today))}>
					Start 15-min session
				</button>
				<p>
					{preview.length} cards from {previewTopics} topics: due cards first, then weak ones, then new ones, interleaved so no two neighbours share a
					topic.
				</p>
			</div>

			<div className="rc-cols">
				<section>
					<h3>Due now</h3>
					{stats.dueByPage.length === 0 ? (
						<p className="conn-empty">Nothing due. Start a session to practise new cards.</p>
					) : (
						<ul className="rc-list">
							{stats.dueByPage.map((p) => (
								<li key={p.url}>
									<a href={p.url + '#practice'}>{p.title}</a>
									<span>
										{p.area} · {p.n} card{p.n === 1 ? '' : 's'}
									</span>
								</li>
							))}
						</ul>
					)}
				</section>
				<section>
					<h3>Weakest concepts</h3>
					{stats.weakest.length === 0 ? (
						<p className="conn-empty">Rate some cards and your weakest concepts show up here.</p>
					) : (
						<ul className="rc-list">
							{stats.weakest.map((p) => (
								<li key={p.url}>
									<a href={p.url + '#practice'}>{p.title}</a>
									<span className="rc-meter" title={`${Math.round(p.score * 100)}% weak`}>
										<i style={{ width: `${Math.round(p.score * 100)}%` }} />
									</span>
								</li>
							))}
						</ul>
					)}
				</section>
			</div>

			<div className="rc-io">
				<button type="button" className="btn" onClick={download}>
					Export progress (JSON)
				</button>
				<button type="button" className="btn" onClick={() => fileRef.current?.click()}>
					Import progress
				</button>
				<input
					ref={fileRef}
					type="file"
					accept="application/json,.json"
					hidden
					onChange={(e) => {
						const f = e.target.files?.[0];
						if (f) void upload(f);
						e.target.value = '';
					}}
				/>
				{msg && (
					<span className="rc-msg" role="status">
						{msg}
					</span>
				)}
			</div>
		</div>
	);
}
