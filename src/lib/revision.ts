import { readStorage, writeStorage } from './storage';

export const REVISED_EVENT = 'fn:revised';
const key = (slug: string) => `fn:revised:${slug}`;

export function todayISO(now = new Date()): string {
	const y = now.getFullYear();
	const m = String(now.getMonth() + 1).padStart(2, '0');
	const d = String(now.getDate()).padStart(2, '0');
	return `${y}-${m}-${d}`;
}

/** Local "mark as revised" date, if the reader has marked this note. */
export function getLocalReviewed(slug: string): string | null {
	const v = readStorage(key(slug));
	return v && /^\d{4}-\d{2}-\d{2}$/.test(v) ? v : null;
}

export function markRevised(slug: string, date = todayISO()): void {
	writeStorage(key(slug), date);
	if (typeof window !== 'undefined') {
		window.dispatchEvent(new CustomEvent(REVISED_EVENT, { detail: { slug, date } }));
	}
}

export function clearRevised(slug: string): void {
	writeStorage(key(slug), null);
	if (typeof window !== 'undefined') {
		window.dispatchEvent(new CustomEvent(REVISED_EVENT, { detail: { slug, date: null } }));
	}
}

const DAY = 86_400_000;
const parse = (iso: string) => {
	const [y, m, d] = iso.split('-').map(Number);
	return Date.UTC(y, m - 1, d);
};

export interface DueInfo {
	reviewed: string | null;
	due: string | null;
	/** Negative = overdue by N days, 0 = due today. */
	daysUntilDue: number | null;
	source: 'local' | 'frontmatter' | 'none';
}

export function dueInfo(
	slug: string,
	frontmatterReviewed: string | null,
	intervalDays: number,
	today = todayISO(),
): DueInfo {
	const local = getLocalReviewed(slug);
	// The most recent of the two dates wins, so editing frontmatter later still counts.
	const reviewed =
		local && frontmatterReviewed ? (local > frontmatterReviewed ? local : frontmatterReviewed) : local ?? frontmatterReviewed;
	if (!reviewed) return { reviewed: null, due: null, daysUntilDue: null, source: 'none' };
	const dueMs = parse(reviewed) + intervalDays * DAY;
	const due = new Date(dueMs).toISOString().slice(0, 10);
	return {
		reviewed,
		due,
		daysUntilDue: Math.round((dueMs - parse(today)) / DAY),
		source: local && reviewed === local ? 'local' : 'frontmatter',
	};
}

export function describeDue(days: number | null): string {
	if (days === null) return 'Never reviewed';
	if (days < -1) return `${-days} days overdue`;
	if (days === -1) return '1 day overdue';
	if (days === 0) return 'Due today';
	if (days === 1) return 'Due tomorrow';
	return `Due in ${days} days`;
}

export function formatDate(iso: string | null): string {
	if (!iso) return '—';
	const [y, m, d] = iso.split('-').map(Number);
	return new Date(Date.UTC(y, m - 1, d)).toLocaleDateString('en-GB', {
		day: 'numeric',
		month: 'short',
		year: 'numeric',
		timeZone: 'UTC',
	});
}
