/**
 * Spaced repetition for practice items.
 *
 * Intervals: Forgot → 1 day, Shaky → 3 days, Got it → 7 days, and each further
 * *consecutive* Got it doubles the interval (7 → 14 → 28 → 56), capped at 60 days.
 *
 * Everything lives in localStorage under `fn:` keys and goes through the
 * try/catch helpers in ./storage, so it is SSR-safe and survives blocked storage.
 */
import { readJSON, readStorage, writeJSON, writeStorage } from './storage';
import { todayISO } from './revision';

export type Rating = 'got' | 'shaky' | 'forgot';

export interface ItemState {
	due: string;
	interval: number;
	/** Consecutive "got" ratings. */
	streak: number;
	last: string;
	rating: Rating;
	reviews: number;
	lapses: number;
}

export const SRS_KEY = 'fn:srs:v1';
export const ACTIVITY_KEY = 'fn:activity:v1';
export const SRS_EVENT = 'fn:srs';
export const MAX_INTERVAL = 60;

const DAY = 86_400_000;
const addDays = (iso: string, n: number) => {
	const [y, m, d] = iso.split('-').map(Number);
	return new Date(Date.UTC(y, m - 1, d) + n * DAY).toISOString().slice(0, 10);
};
export const daysBetween = (a: string, b: string) => {
	const p = (s: string) => {
		const [y, m, d] = s.split('-').map(Number);
		return Date.UTC(y, m - 1, d);
	};
	return Math.round((p(b) - p(a)) / DAY);
};

/** Pure scheduling rule, exported for tests. */
export function nextInterval(prev: ItemState | undefined, rating: Rating): { interval: number; streak: number } {
	if (rating === 'forgot') return { interval: 1, streak: 0 };
	if (rating === 'shaky') return { interval: 3, streak: 0 };
	const streak = prev?.rating === 'got' ? prev.streak + 1 : 1;
	const interval = streak === 1 ? 7 : Math.min(MAX_INTERVAL, (prev?.interval ?? 7) * 2);
	return { interval, streak };
}

export function loadStates(): Record<string, ItemState> {
	const v = readJSON<Record<string, ItemState>>(SRS_KEY, {});
	return v && typeof v === 'object' ? v : {};
}

export function getState(id: string): ItemState | undefined {
	return loadStates()[id];
}

export function rate(id: string, rating: Rating, today = todayISO()): ItemState {
	const states = loadStates();
	const prev = states[id];
	const { interval, streak } = nextInterval(prev, rating);
	const next: ItemState = {
		due: addDays(today, interval),
		interval,
		streak,
		last: today,
		rating,
		reviews: (prev?.reviews ?? 0) + 1,
		lapses: (prev?.lapses ?? 0) + (rating === 'forgot' ? 1 : 0),
	};
	states[id] = next;
	writeJSON(SRS_KEY, states);
	const days = new Set(readJSON<string[]>(ACTIVITY_KEY, []));
	days.add(today);
	writeJSON(ACTIVITY_KEY, [...days].sort().slice(-400));
	if (typeof window !== 'undefined') window.dispatchEvent(new CustomEvent(SRS_EVENT, { detail: { id, state: next } }));
	return next;
}

/** Days in a row (ending today, or yesterday if nothing yet today) with at least one review. */
export function currentStreak(today = todayISO()): number {
	const days = new Set(readJSON<string[]>(ACTIVITY_KEY, []));
	let cursor = days.has(today) ? today : addDays(today, -1);
	let n = 0;
	while (days.has(cursor)) {
		n++;
		cursor = addDays(cursor, -1);
	}
	return n;
}

export function isDue(state: ItemState | undefined, today = todayISO()): boolean {
	return !!state && state.due <= today;
}

/** 0 = solid, 1 = weak. Unseen items return null. */
export function weakness(state: ItemState | undefined): number | null {
	if (!state) return null;
	const r = state.rating === 'forgot' ? 1 : state.rating === 'shaky' ? 0.6 : 0;
	return Math.min(1, r * 0.7 + Math.min(state.lapses, 3) * 0.1);
}

// ---------------------------------------------------------------------------
// Export / import of all progress (every `fn:` key)
// ---------------------------------------------------------------------------

export interface ProgressFile {
	app: 'field-notes';
	version: 1;
	exported: string;
	data: Record<string, string>;
}

export function exportProgress(): ProgressFile {
	const data: Record<string, string> = {};
	try {
		if (typeof window !== 'undefined') {
			for (let i = 0; i < window.localStorage.length; i++) {
				const k = window.localStorage.key(i);
				if (k && k.startsWith('fn:')) data[k] = window.localStorage.getItem(k) ?? '';
			}
		}
	} catch {
		/* storage blocked: export what we have (nothing) */
	}
	return { app: 'field-notes', version: 1, exported: new Date().toISOString(), data };
}

/**
 * Merge an exported file into this browser. For SRS state the newer review of
 * each item wins, so importing an older backup never loses recent progress.
 */
export function importProgress(raw: unknown): { keys: number; items: number } {
	const file = raw as ProgressFile;
	if (!file || file.app !== 'field-notes' || typeof file.data !== 'object') {
		throw new Error('This is not a Field Notes progress file.');
	}
	let keys = 0;
	let items = 0;
	for (const [k, v] of Object.entries(file.data)) {
		if (!k.startsWith('fn:') || typeof v !== 'string') continue;
		if (k === SRS_KEY) {
			let incoming: Record<string, ItemState> = {};
			try {
				incoming = JSON.parse(v);
			} catch {
				continue;
			}
			const mine = loadStates();
			for (const [id, s] of Object.entries(incoming)) {
				if (!mine[id] || (s.last ?? '') > (mine[id].last ?? '')) {
					mine[id] = s;
					items++;
				}
			}
			writeJSON(SRS_KEY, mine);
		} else if (k === ACTIVITY_KEY) {
			let incoming: string[] = [];
			try {
				incoming = JSON.parse(v);
			} catch {
				continue;
			}
			const days = new Set([...readJSON<string[]>(ACTIVITY_KEY, []), ...incoming]);
			writeJSON(ACTIVITY_KEY, [...days].sort().slice(-400));
		} else if (readStorage(k) === null) {
			writeStorage(k, v);
		}
		keys++;
	}
	if (typeof window !== 'undefined') window.dispatchEvent(new CustomEvent(SRS_EVENT, { detail: { import: true } }));
	return { keys, items };
}
