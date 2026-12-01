import { useEffect, useState } from 'react';
import { readStorage, writeStorage } from '../lib/storage';

interface Change {
	date: string;
	summary: string;
	sections: string[];
}
interface Props {
	slug: string;
	changelog: Change[];
}

const visitKey = (slug: string) => `fn:visit:${slug}`;

/** Normalise "2026-12-01" or a full ISO timestamp to a comparable ISO string. */
const norm = (d: string) => (d.length === 10 ? `${d}T00:00:00.000Z` : new Date(d).toISOString());

/** Wrap a heading and everything up to the next heading of the same or higher level. */
function sectionNodes(id: string): HTMLElement[] {
	const h = document.getElementById(id);
	if (!h) return [];
	const level = Number(h.tagName.slice(1)) || 2;
	const start = (h.closest('.sl-heading-wrapper') as HTMLElement | null) ?? h;
	const nodes: HTMLElement[] = [start];
	let el = start.nextElementSibling as HTMLElement | null;
	while (el) {
		const head = el.matches('h1,h2,h3,h4,h5,h6') ? el : el.querySelector(':scope > h1,:scope > h2,:scope > h3,:scope > h4');
		if (head && el.matches('h1,h2,h3,h4,h5,h6,.sl-heading-wrapper') && Number(head.tagName.slice(1)) <= level) break;
		nodes.push(el);
		el = el.nextElementSibling as HTMLElement | null;
	}
	return nodes;
}

/**
 * "What's new since your last visit": compares the page changelog with the
 * time this browser last opened the page, lists the changes, jumps to and
 * highlights only the changed sections. The first visit just records the time.
 */
export default function WhatsNew({ slug, changelog }: Props) {
	const [fresh, setFresh] = useState<Change[]>([]);
	const [since, setSince] = useState<string | null>(null);
	const [dismissed, setDismissed] = useState(false);

	useEffect(() => {
		const last = readStorage(visitKey(slug));
		const url = new URL(location.href);
		const forced = url.searchParams.get('whatsnew'); // ?whatsnew=all shows every entry (for checking)
		const news =
			forced === 'all'
				? changelog
				: last
					? changelog.filter((c) => norm(c.date) > last)
					: [];
		setSince(last);
		setFresh(news);
		writeStorage(visitKey(slug), new Date().toISOString());
		const ids = [...new Set(news.flatMap((c) => c.sections))];
		for (const id of ids) for (const n of sectionNodes(id)) n.classList.add('is-new');
	}, [slug, changelog]);

	if (!fresh.length || dismissed) return null;
	const ids = [...new Set(fresh.flatMap((c) => c.sections))];
	const label = (id: string) => document.getElementById(id)?.textContent?.trim() ?? id;

	return (
		<aside className="whats-new not-content" aria-label="What's new since your last visit">
			<div className="wn-head">
				<strong>🆕 What's new since your last visit</strong>
				{since && <span className="wn-since">last opened {new Date(since).toLocaleDateString()}</span>}
				<button type="button" className="btn btn-ghost wn-close" onClick={() => {
					setDismissed(true);
					document.querySelectorAll('.is-new').forEach((n) => n.classList.remove('is-new'));
				}}>
					Dismiss
				</button>
			</div>
			<ul className="wn-list">
				{fresh.map((c, i) => (
					<li key={i}>
						<span className="wn-date">{c.date.slice(0, 10)}</span> {c.summary}
					</li>
				))}
			</ul>
			{ids.length > 0 && (
				<div className="wn-jumps">
					{ids.map((id) => (
						<button
							key={id}
							type="button"
							className="btn"
							onClick={() => {
								const nodes = sectionNodes(id);
								nodes[0]?.scrollIntoView({ behavior: 'smooth', block: 'start' });
								nodes.forEach((n) => {
									n.classList.remove('is-flash');
									void n.offsetWidth;
									n.classList.add('is-flash');
								});
							}}
						>
							Jump to “{label(id)}”
						</button>
					))}
				</div>
			)}
		</aside>
	);
}
