import { useEffect, useMemo, useState } from 'react';
import type { NoteSummary } from '../data/notes';
import { REVISED_EVENT, describeDue, dueInfo, formatDate, markRevised, todayISO, type DueInfo } from '../lib/revision';

interface Props {
	notes: NoteSummary[];
	/** Compact list for the home page: only the most urgent few. */
	compact?: boolean;
	limit?: number;
	/** Link to the full queue (shown in compact mode). */
	moreHref?: string;
}

type Filter = 'all' | 'overdue' | 'week';

export default function ReviseDashboard({ notes, compact = false, limit = 4, moreHref }: Props) {
	const [today, setToday] = useState<string | null>(null);
	const [tick, setTick] = useState(0);
	const [filter, setFilter] = useState<Filter>('all');

	useEffect(() => {
		setToday(todayISO());
		const bump = () => setTick((t) => t + 1);
		window.addEventListener(REVISED_EVENT, bump);
		window.addEventListener('storage', bump);
		return () => {
			window.removeEventListener(REVISED_EVENT, bump);
			window.removeEventListener('storage', bump);
		};
	}, []);

	const rows = useMemo(() => {
		const withDue = notes.map((n) => ({
			note: n,
			// Before hydration, fall back to frontmatter-only dates (no localStorage on the server).
			due: today
				? dueInfo(n.slug, n.lastReviewed, n.reviewIntervalDays, today)
				: ({ reviewed: n.lastReviewed, due: null, daysUntilDue: null, source: 'frontmatter' } as DueInfo),
		}));
		return withDue.sort((a, b) => (a.due.daysUntilDue ?? -1e9) - (b.due.daysUntilDue ?? -1e9));
		// eslint-disable-next-line react-hooks/exhaustive-deps
	}, [notes, today, tick]);

	const overdue = rows.filter((r) => (r.due.daysUntilDue ?? -1) < 0).length;
	const dueToday = rows.filter((r) => r.due.daysUntilDue === 0).length;
	const thisWeek = rows.filter((r) => (r.due.daysUntilDue ?? -1) <= 7).length;

	const visible = rows
		.filter((r) => {
			const d = r.due.daysUntilDue ?? -1;
			if (filter === 'overdue') return d < 0;
			if (filter === 'week') return d <= 7;
			return true;
		})
		.slice(0, compact ? limit : undefined);

	return (
		<div className={`queue not-content${compact ? ' is-compact' : ''}`}>
			{!compact && (
				<div className="queue-summary">
					<div className="stat">
						<span className="stat-num is-overdue">{today ? overdue : '–'}</span>
						<span className="stat-label">overdue</span>
					</div>
					<div className="stat">
						<span className="stat-num">{today ? dueToday : '–'}</span>
						<span className="stat-label">due today</span>
					</div>
					<div className="stat">
						<span className="stat-num">{today ? thisWeek : '–'}</span>
						<span className="stat-label">due within 7 days</span>
					</div>
					<div className="chip-group" role="group" aria-label="Filter notes">
						{(
							[
								['all', 'All notes'],
								['overdue', 'Overdue'],
								['week', 'Next 7 days'],
							] as const
						).map(([k, label]) => (
							<button key={k} type="button" className={`chip${filter === k ? ' is-active' : ''}`} aria-pressed={filter === k} onClick={() => setFilter(k)}>
								{label}
							</button>
						))}
					</div>
				</div>
			)}

			{visible.length === 0 ? (
				<p className="queue-empty">Nothing here. Every note in this view is up to date.</p>
			) : (
				<ul className="queue-list">
					{visible.map(({ note, due }) => {
						const d = due.daysUntilDue;
						const state = d === null ? 'unknown' : d < 0 ? 'overdue' : d === 0 ? 'today' : d <= 3 ? 'soon' : 'later';
						const revisedToday = due.source === 'local' && due.reviewed === today;
						return (
							<li key={note.slug} className={`queue-item is-${state}`}>
								<span className="queue-marker" aria-hidden="true" />
								<div className="queue-main">
									<a className="queue-title no-preview" href={`${note.url}?mode=quick`}>
										{note.title}
									</a>
									{!compact && <p className="queue-desc">{note.description}</p>}
									<p className="queue-meta">
										<span className={`due-pill${state === 'overdue' ? ' is-overdue' : state === 'today' ? ' is-today' : ''}`}>
											{today ? describeDue(d) : 'Checking…'}
										</span>
										<span>Reviewed {formatDate(due.reviewed)}</span>
										{!compact && <span>Every {note.reviewIntervalDays} days</span>}
									</p>
								</div>
								{!compact && (
									<button
										type="button"
										className="btn revise-btn"
										disabled={revisedToday}
										onClick={() => markRevised(note.slug)}
										aria-label={revisedToday ? `${note.title} revised today` : `Mark ${note.title} as revised`}
									>
										{revisedToday ? 'Revised today' : 'Mark as revised'}
									</button>
								)}
							</li>
						);
					})}
				</ul>
			)}
			{compact && moreHref && (
				<a className="queue-more no-preview" href={moreHref}>
					Open the full revision queue
				</a>
			)}
		</div>
	);
}
