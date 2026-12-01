/** localStorage helpers that never throw (SSR, private mode, blocked storage). */
export function readStorage(key: string): string | null {
	try {
		if (typeof window === 'undefined') return null;
		return window.localStorage.getItem(key);
	} catch {
		return null;
	}
}

export function writeStorage(key: string, value: string | null): void {
	try {
		if (typeof window === 'undefined') return;
		if (value === null) window.localStorage.removeItem(key);
		else window.localStorage.setItem(key, value);
	} catch {
		/* storage unavailable: keep working in memory only */
	}
}

export function readJSON<T>(key: string, fallback: T): T {
	const raw = readStorage(key);
	if (!raw) return fallback;
	try {
		return JSON.parse(raw) as T;
	} catch {
		return fallback;
	}
}

export function writeJSON(key: string, value: unknown): void {
	writeStorage(key, JSON.stringify(value));
}
