import { useEffect, useMemo, useRef, useState } from 'react';
import { getState, rate, SRS_EVENT, daysBetween, type ItemState, type Rating } from '../lib/srs';
import { todayISO } from '../lib/revision';

export interface PracticeCard {
	id: string;
	kind: 'recall' | 'grill' | 'breakit' | 'runit' | 'explain';
	/** Pre-rendered HTML (inline markup + KaTeX done at build time). */
	promptHtml: string;
	answerHtml: string;
	title?: string;
	// run-it
	code?: string;
	answer?: number;
	tolerance?: number;
	unit?: string;
	// explain-it
	seconds?: number;
	/** concept | why | compare | calculate | scenario | trap */
	qtype?: string;
	/** 1 basic · 2 solid · 3 hard */
	level?: number;
	/** Page the card comes from (shown on the Q&A page). */
	source?: { title: string; url: string };
}

const LEVELS = ['', 'Basic', 'Solid', 'Hard'];

export function CardChips({ card }: { card: PracticeCard }) {
	if (!card.qtype && !card.level && !card.source) return null;
	return (
		<div className="pr-chips">
			{card.source && (
				<a className="pr-chip pr-chip-src no-preview" href={card.source.url} target="_blank" rel="noopener">
					{card.source.title}
				</a>
			)}
			{card.qtype && <span className={`pr-chip pr-chip-${card.qtype}`}>{card.qtype}</span>}
			{card.level ? <span className={`pr-chip pr-lvl pr-lvl-${card.level}`}>{LEVELS[card.level]}</span> : null}
		</div>
	);
}

interface Props {
	cards: PracticeCard[];
}

const MODES = [
	{ id: 'recall', label: 'Recall', hint: 'Type what you remember, reveal, then rate yourself.' },
	{ id: 'grill', label: 'Grill', hint: 'Tough interview follow-ups. Answer out loud or in the box first.' },
	{ id: 'breakit', label: 'Break-it', hint: 'A production incident. Write your diagnosis, then read the postmortem.' },
	{ id: 'runit', label: 'Run-it', hint: 'Predict the number, run the code, compare.' },
	{ id: 'explain', label: 'Explain-it', hint: 'Explain it out loud in two minutes. Hide the script and try.' },
] as const;

const RATINGS: { id: Rating; label: string }[] = [
	{ id: 'got', label: 'Got it' },
	{ id: 'shaky', label: 'Shaky' },
	{ id: 'forgot', label: 'Forgot' },
];

function useItemState(id: string) {
	const [state, setState] = useState<ItemState | undefined>(undefined);
	useEffect(() => {
		setState(getState(id));
		const on = () => setState(getState(id));
		window.addEventListener(SRS_EVENT, on);
		window.addEventListener('storage', on);
		return () => {
			window.removeEventListener(SRS_EVENT, on);
			window.removeEventListener('storage', on);
		};
	}, [id]);
	return state;
}

export function RateBar({ id }: { id: string }) {
	const state = useItemState(id);
	const today = todayISO();
	return (
		<div className="pr-rate" role="group" aria-label="How well did you know it?">
			{RATINGS.map((r) => (
				<button
					key={r.id}
					type="button"
					className={`btn pr-rate-${r.id}${state?.last === today && state.rating === r.id ? ' is-picked' : ''}`}
					onClick={() => rate(id, r.id)}
				>
					{r.label}
				</button>
			))}
			<span className="pr-next" aria-live="polite">
				{state ? `Next review in ${Math.max(0, daysBetween(today, state.due))} day${daysBetween(today, state.due) === 1 ? '' : 's'}` : 'Not rated yet'}
			</span>
		</div>
	);
}

export function RevealCard({ card, placeholder, answerLabel }: { card: PracticeCard; placeholder: string; answerLabel: string }) {
	const [draft, setDraft] = useState('');
	const [shown, setShown] = useState(false);
	useEffect(() => {
		setDraft('');
		setShown(false);
	}, [card.id]);
	return (
		<div className="pr-card">
			<CardChips card={card} />
			<div className="pr-prompt" dangerouslySetInnerHTML={{ __html: card.promptHtml }} />
			<label className="pr-draft">
				<span className={shown ? 'pr-answer-label' : 'sr-only'}>Your answer</span>
				<textarea rows={3} value={draft} placeholder={placeholder} onChange={(e) => setDraft(e.target.value)} />
			</label>
			{!shown ? (
				<button type="button" className="btn btn-primary" onClick={() => setShown(true)}>
					Reveal {answerLabel.toLowerCase()}
				</button>
			) : (
				<>
					<div className="pr-answer">
						<span className="pr-answer-label">{answerLabel}</span>
						<div dangerouslySetInnerHTML={{ __html: card.answerHtml }} />
					</div>
					<RateBar id={card.id} />
				</>
			)}
		</div>
	);
}

function lastNumber(s: string): number | null {
	const m = s.match(/-?\d+(?:\.\d+)?(?:e[+-]?\d+)?/gi);
	return m ? Number(m[m.length - 1]) : null;
}

function RunCard({ card }: { card: PracticeCard }) {
	const [guess, setGuess] = useState('');
	const [status, setStatus] = useState<'idle' | 'loading' | 'done' | 'error'>('idle');
	const [out, setOut] = useState('');
	const [value, setValue] = useState<number | null>(null);
	useEffect(() => {
		setGuess('');
		setStatus('idle');
		setOut('');
		setValue(null);
	}, [card.id]);

	const needsLocal = /^\s*(import|from)\s+(torch|transformers|tiktoken|sentence_transformers)\b/m.test(card.code ?? '');

	async function run() {
		if (needsLocal) {
			setOut('This snippet needs PyTorch (or another library the in-browser Python cannot load). Run it locally; the stored answer is shown below.');
			setValue(null);
			setStatus('done');
			return;
		}
		setStatus('loading');
		try {
			const { runPython } = await import('../lib/pyodide');
			const r = await runPython(card.code ?? '');
			setOut((r.stdout + (r.error ? '\n' + r.error : '')).trim());
			setValue(r.error ? null : lastNumber(r.stdout));
			setStatus(r.error ? 'error' : 'done');
		} catch (e) {
			setOut(String(e));
			setStatus('error');
		}
	}
	const g = guess.trim() === '' ? null : Number(guess);
	const target = value ?? card.answer ?? null;
	const rel = g !== null && target !== null && !Number.isNaN(g) ? Math.abs(g - target) / Math.max(1e-12, Math.abs(target)) : null;
	const verdict = rel === null ? null : rel <= (card.tolerance ?? 0.05) ? 'close' : rel <= 0.5 ? 'near' : 'far';

	return (
		<div className="pr-card">
			<div className="pr-prompt" dangerouslySetInnerHTML={{ __html: card.promptHtml }} />
			<details className="pr-code">
				<summary>Show the code that will run</summary>
				<pre>
					<code>{card.code}</code>
				</pre>
			</details>
			<div className="pr-run-row">
				<label className="field">
					<span className="field-label">Your prediction{card.unit ? ` (${card.unit})` : ''}</span>
					<input type="number" step="any" value={guess} onChange={(e) => setGuess(e.target.value)} />
				</label>
				<button type="button" className="btn btn-run" onClick={run} disabled={status === 'loading' || guess.trim() === ''}>
					{status === 'loading' ? 'Running… (first run loads Python, ~10 s)' : needsLocal ? 'Reveal answer (run locally)' : '▶ Run and compare'}
				</button>
			</div>
			{guess.trim() === '' && status === 'idle' && <p className="pr-muted">Commit to a number first. Guessing is the point.</p>}
			{status !== 'idle' && status !== 'loading' && (
				<div className="pr-answer">
					<pre className="pr-out">{out || '(no output)'}</pre>
					{target !== null && (
						<p className={`pr-verdict is-${verdict}`}>
							Actual: <strong>{target.toLocaleString('en-US', { maximumSignificantDigits: 6 })}</strong>
							{card.unit ? ` ${card.unit}` : ''}. Your guess: {g?.toLocaleString('en-US', { maximumSignificantDigits: 6 })}.{' '}
							{verdict === 'close' ? 'Spot on.' : verdict === 'near' ? 'In the right ballpark.' : 'Off by a lot: work out which step you got wrong.'}
						</p>
					)}
					<div dangerouslySetInnerHTML={{ __html: card.answerHtml }} />
					<RateBar id={card.id} />
				</div>
			)}
		</div>
	);
}

function ExplainCard({ card }: { card: PracticeCard }) {
	const total = card.seconds ?? 120;
	const [left, setLeft] = useState(total);
	const [running, setRunning] = useState(false);
	const [hidden, setHidden] = useState(true);
	const timer = useRef<number | null>(null);
	useEffect(() => {
		if (!running) return;
		timer.current = window.setInterval(() => setLeft((l) => (l <= 1 ? (setRunning(false), 0) : l - 1)), 1000);
		return () => {
			if (timer.current) window.clearInterval(timer.current);
		};
	}, [running]);
	const mm = String(Math.floor(left / 60));
	const ss = String(left % 60).padStart(2, '0');
	const pct = ((total - left) / total) * 100;
	return (
		<div className="pr-card">
			<div className="pr-prompt" dangerouslySetInnerHTML={{ __html: card.promptHtml }} />
			<div className="pr-timer" data-done={left === 0 ? '' : undefined}>
				<div className="pr-clock" role="timer" aria-live="off">
					{mm}:{ss}
				</div>
				<div className="pr-clock-bar" aria-hidden="true">
					<span style={{ width: `${pct}%` }} />
				</div>
				<div className="pr-timer-btns">
					<button type="button" className="btn btn-primary" onClick={() => setRunning((r) => !r)} disabled={left === 0}>
						{running ? 'Pause' : left === total ? 'Start 2-minute timer' : 'Resume'}
					</button>
					<button
						type="button"
						className="btn"
						onClick={() => {
							setRunning(false);
							setLeft(total);
						}}
					>
						Reset
					</button>
					<button type="button" className="btn btn-ghost" aria-pressed={!hidden} onClick={() => setHidden((h) => !h)}>
						{hidden ? 'Show script' : 'Hide script'}
					</button>
				</div>
				{left === 0 && <p className="pr-muted">Time. Now compare with the script and rate yourself.</p>}
			</div>
			{!hidden && <div className="pr-script" dangerouslySetInnerHTML={{ __html: card.answerHtml }} />}
			<RateBar id={card.id} />
		</div>
	);
}

export default function Practice({ cards }: Props) {
	const available = MODES.filter((m) => cards.some((c) => c.kind === m.id));
	const [mode, setMode] = useState<string>(available[0]?.id ?? 'recall');
	const [idx, setIdx] = useState(0);
	const list = useMemo(() => cards.filter((c) => c.kind === mode), [cards, mode]);
	useEffect(() => setIdx(0), [mode]);
	if (!available.length) return null;
	const card = list[Math.min(idx, list.length - 1)];
	const info = MODES.find((m) => m.id === mode)!;

	return (
		<div className="practice not-content">
			<div className="pr-tabs" role="tablist" aria-label="Practice modes">
				{available.map((m) => (
					<button
						key={m.id}
						type="button"
						role="tab"
						aria-selected={mode === m.id}
						className="pr-tab"
						onClick={() => setMode(m.id)}
					>
						{m.label}
						<span className="pr-count">{cards.filter((c) => c.kind === m.id).length}</span>
					</button>
				))}
			</div>
			<p className="pr-hint">{info.hint}</p>
			{card &&
				(card.kind === 'runit' ? (
					<RunCard card={card} />
				) : card.kind === 'explain' ? (
					<ExplainCard card={card} />
				) : (
					<RevealCard
						card={card}
						placeholder={card.kind === 'breakit' ? 'Your diagnosis: what broke, and how would you confirm it?' : 'Type your answer before revealing…'}
						answerLabel={card.kind === 'breakit' ? 'Postmortem' : 'Answer'}
					/>
				))}
			{list.length > 1 && (
				<div className="pr-nav">
					<button type="button" className="btn btn-ghost" onClick={() => setIdx((i) => Math.max(0, i - 1))} disabled={idx === 0}>
						← Previous
					</button>
					<span className="pr-pos">
						{idx + 1} / {list.length}
					</span>
					<button
						type="button"
						className="btn btn-ghost"
						onClick={() => setIdx((i) => Math.min(list.length - 1, i + 1))}
						disabled={idx >= list.length - 1}
					>
						Next →
					</button>
				</div>
			)}
		</div>
	);
}
