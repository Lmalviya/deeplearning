import { useEffect, useState } from 'react';
import {
	REVISED_EVENT,
	clearRevised,
	describeDue,
	dueInfo,
	formatDate,
	markRevised,
	todayISO,
} from '../lib/revision';

interface Props {
	slug: string;
	lastReviewed: string | null;
	intervalDays: number;
}

/** Shows the last-reviewed date and stores "revised today" in localStorage. */
export default function ReviseButton({ slug, lastReviewed, intervalDays }: Props) {
	// SSR renders the frontmatter date; the effect swaps in the local one.
	const [info, setInfo] = useState({ reviewed: lastReviewed, days: null as number | null, local: false });

	useEffect(() => {
		const refresh = () => {
			const d = dueInfo(slug, lastReviewed, intervalDays);
			setInfo({ reviewed: d.reviewed, days: d.daysUntilDue, local: d.source === 'local' });
		};
		refresh();
		window.addEventListener(REVISED_EVENT, refresh);
		window.addEventListener('storage', refresh);
		return () => {
			window.removeEventListener(REVISED_EVENT, refresh);
			window.removeEventListener('storage', refresh);
		};
	}, [slug, lastReviewed, intervalDays]);

	const revisedToday = info.local && info.reviewed === todayISO();
	const overdue = info.days !== null && info.days < 0;

	return (
		<div className="revise">
			<span className="revise-status">
				Last reviewed <time dateTime={info.reviewed ?? undefined}>{formatDate(info.reviewed)}</time>
				{info.days !== null && (
					<span className={`due-pill${overdue ? ' is-overdue' : info.days === 0 ? ' is-today' : ''}`}>
						{describeDue(info.days)}
					</span>
				)}
			</span>
			{revisedToday ? (
				<button
					type="button"
					className="btn btn-ghost revise-btn is-done"
					onClick={() => clearRevised(slug)}
					aria-label="Revised today. Click to undo."
				>
					<svg aria-hidden="true" viewBox="0 0 16 16" width="14" height="14">
						<path
							d="m3.5 8.5 3 3 6-7"
							fill="none"
							stroke="currentColor"
							strokeWidth="1.8"
							strokeLinecap="round"
							strokeLinejoin="round"
						/>
					</svg>
					Revised today
					<span className="revise-undo">Undo</span>
				</button>
			) : (
				<button type="button" className="btn revise-btn" onClick={() => markRevised(slug)}>
					Mark as revised
				</button>
			)}
		</div>
	);
}
