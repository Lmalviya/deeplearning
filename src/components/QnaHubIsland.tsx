import { useEffect, useMemo, useState } from 'react';
import { RevealCard, type PracticeCard } from './Practice';
import { getState, isDue, SRS_EVENT } from '../lib/srs';

export interface HubPage {
	slug: string;
	title: string;
}
type HubCard = PracticeCard & { page: string };

const TYPES = ['concept', 'why', 'compare', 'calculate', 'scenario', 'trap'];
const LEVELS = [
	{ v: 1, label: 'Basic' },
	{ v: 2, label: 'Solid' },
	{ v: 3, label: 'Hard' },
];

function shuffle<T>(xs: T[], seed: number): T[] {
	const a = xs.slice();
	let s = seed || 1;
	for (let i = a.length - 1; i > 0; i--) {
		s = (s * 1103515245 + 12345) & 0x7fffffff;
		const j = s % (i + 1);
		[a[i], a[j]] = [a[j], a[i]];
	}
	return a;
}

/** All questions from several pages: filter by page, type and level; by topic or mixed. */
export default function QnaHubIsland({ pages, cards }: { pages: HubPage[]; cards: HubCard[] }) {
	const [on, setOn] = useState<string[]>(pages.map((p) => p.slug));
	const [qtype, setQtype] = useState('');
	const [level, setLevel] = useState(0);
	const [onlyDue, setOnlyDue] = useState(false);
	const [mixed, setMixed] = useState(false);
	const [seed, setSeed] = useState(1);
	const [idx, setIdx] = useState(0);
	const [tick, setTick] = useState(0);

	useEffect(() => {
		const f = () => setTick((t) => t + 1);
		window.addEventListener(SRS_EVENT, f);
		return () => window.removeEventListener(SRS_EVENT, f);
	}, []);

	const list = useMemo(() => {
		const order = new Map(pages.map((p, i) => [p.slug, i]));
		let xs = cards.filter(
			(c) =>
				on.includes(c.page) &&
				(!qtype || c.qtype === qtype) &&
				(!level || c.level === level) &&
				(!onlyDue || !getState(c.id) || isDue(getState(c.id))),
		);
		xs = xs.sort((a, b) => (order.get(a.page) ?? 0) - (order.get(b.page) ?? 0));
		return mixed ? shuffle(xs, seed) : xs;
		// tick re-reads ratings for the "due" filter
	}, [cards, pages, on, qtype, level, onlyDue, mixed, seed, tick]); // eslint-disable-line react-hooks/exhaustive-deps

	useEffect(() => setIdx(0), [on, qtype, level, onlyDue, mixed, seed]);
	const card = list[Math.min(idx, Math.max(0, list.length - 1))];
	const toggle = (slug: string) => setOn((xs) => (xs.includes(slug) ? xs.filter((s) => s !== slug) : [...xs, slug]));

	return (
		<div className="practice qna-hub not-content">
			<div className="qh-row" role="group" aria-label="Pages">
				{pages.map((p) => (
					<button key={p.slug} type="button" className={`sd-tab${on.includes(p.slug) ? ' is-on' : ''}`} aria-pressed={on.includes(p.slug)} onClick={() => toggle(p.slug)}>
						{p.title} <span className="pr-count">{cards.filter((c) => c.page === p.slug).length}</span>
					</button>
				))}
			</div>
			<div className="qh-row qh-controls">
				<label>
					Type{' '}
					<select value={qtype} onChange={(e) => setQtype(e.target.value)}>
						<option value="">all</option>
						{TYPES.map((t) => (
							<option key={t} value={t}>
								{t}
							</option>
						))}
					</select>
				</label>
				<label>
					Level{' '}
					<select value={level} onChange={(e) => setLevel(Number(e.target.value))}>
						<option value={0}>all</option>
						{LEVELS.map((l) => (
							<option key={l.v} value={l.v}>
								{l.label}
							</option>
						))}
					</select>
				</label>
				<label>
					<input type="checkbox" checked={onlyDue} onChange={(e) => setOnlyDue(e.target.checked)} /> Only due or unrated
				</label>
				<div className="qh-mode" role="group" aria-label="Order">
					<button type="button" className={`sd-tab${!mixed ? ' is-on' : ''}`} aria-pressed={!mixed} onClick={() => setMixed(false)}>
						By topic
					</button>
					<button type="button" className={`sd-tab${mixed ? ' is-on' : ''}`} aria-pressed={mixed} onClick={() => (setMixed(true), setSeed(Date.now() % 100000))}>
						Mixed
					</button>
				</div>
			</div>
			<p className="pr-hint">
				{list.length} question{list.length === 1 ? '' : 's'}. Answer first, reveal, then rate: ratings are shared with each page's Practice and the revise queue.
			</p>
			{card ? (
				<RevealCard card={card} placeholder="Type your answer before revealing…" answerLabel="Answer" />
			) : (
				<p className="pr-muted">No questions match these filters.</p>
			)}
			{list.length > 1 && (
				<div className="pr-nav">
					<button type="button" className="btn btn-ghost" onClick={() => setIdx((i) => Math.max(0, i - 1))} disabled={idx === 0}>
						← Previous
					</button>
					<span className="pr-pos">
						{Math.min(idx, list.length - 1) + 1} / {list.length}
					</span>
					<button type="button" className="btn btn-ghost" onClick={() => setIdx((i) => Math.min(list.length - 1, i + 1))} disabled={idx >= list.length - 1}>
						Next →
					</button>
				</div>
			)}
		</div>
	);
}
