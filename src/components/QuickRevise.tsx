import { useEffect, useState } from 'react';
import { writeStorage } from '../lib/storage';

const KEY = 'fn:quick-revise';

interface Props {
	/** Label on the switch. */
	label?: string;
	/** Explanation shown next to the switch while quick mode is on. */
	hint?: string;
}

/**
 * Sticky switch that hides everything except the TL;DR, key formulas and
 * gotcha callouts (any element marked data-qr-keep). The choice is
 * remembered; an inline script applies it before first paint.
 */
export default function QuickRevise({
	label = 'Quick revise',
	hint = 'Showing only the TL;DR, formulas and gotchas',
}: Props) {
	const [on, setOn] = useState(false);

	useEffect(() => {
		setOn(document.documentElement.hasAttribute('data-quick-revise'));
	}, []);

	function toggle() {
		const next = !on;
		setOn(next);
		const root = document.documentElement;
		if (next) root.setAttribute('data-quick-revise', '');
		else root.removeAttribute('data-quick-revise');
		writeStorage(KEY, next ? '1' : '0');
		// Drop ?mode=quick so a reload respects the reader's choice.
		try {
			const url = new URL(window.location.href);
			if (url.searchParams.has('mode')) {
				url.searchParams.delete('mode');
				window.history.replaceState(null, '', url);
			}
		} catch {
			/* ignore */
		}
		const bar = document.querySelector('.qr-bar, .learn-paths');
		if (bar && bar.getBoundingClientRect().top < 0) bar.scrollIntoView({ block: 'start' });
	}

	// "Q" toggles the mode unless the reader is typing.
	useEffect(() => {
		const onKey = (e: KeyboardEvent) => {
			if (e.key !== 'q' || e.metaKey || e.ctrlKey || e.altKey) return;
			const t = e.target as HTMLElement | null;
			if (t && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName))) return;
			document.getElementById('fn-qr-switch')?.click();
		};
		window.addEventListener('keydown', onKey);
		return () => window.removeEventListener('keydown', onKey);
	}, []);

	return (
		<div className="qr" data-on={on ? '' : undefined}>
			<button
				id="fn-qr-switch"
				type="button"
				role="switch"
				aria-checked={on}
				className="qr-switch"
				onClick={toggle}
				title="Toggle quick revise (Q)"
			>
				<svg aria-hidden="true" viewBox="0 0 16 16" width="15" height="15">
					<path d="M9.2 1.5 3 9h4.4l-.8 5.5L13 7H8.6l.6-5.5Z" fill="currentColor" />
				</svg>
				<span className="qr-label">{label}</span>
				<span className="qr-track" aria-hidden="true">
					<span className="qr-thumb" />
				</span>
			</button>
			<span className="qr-hint" aria-live="polite">
				{on ? hint : 'Press Q to switch'}
			</span>
		</div>
	);
}
