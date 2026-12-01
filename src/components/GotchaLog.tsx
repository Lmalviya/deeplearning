import { useEffect, useMemo, useState } from 'react';

interface Entry {
	slug: string;
	url: string;
	page: string;
	area: string;
	areaLabel: string;
	kind: 'gotcha' | 'corrected' | 'conflict' | 'updated' | 'verify' | 'incident';
	title: string;
	html: string;
	text: string;
	source: string | null;
}

const KINDS: { id: Entry['kind']; label: string }[] = [
	{ id: 'gotcha', label: 'Gotchas' },
	{ id: 'corrected', label: '✎ Corrections' },
	{ id: 'conflict', label: '⚖ Resolved conflicts' },
	{ id: 'updated', label: '↻ Updated practice' },
	{ id: 'incident', label: 'Incident root causes' },
	{ id: 'verify', label: '❓ Needs verification' },
];

export default function GotchaLog({ src }: { src: string }) {
	const [all, setAll] = useState<Entry[] | null>(null);
	const [q, setQ] = useState('');
	const [kinds, setKinds] = useState<Set<string>>(new Set());
	const [area, setArea] = useState('');

	useEffect(() => {
		fetch(src)
			.then((r) => r.json())
			.then(setAll)
			.catch(() => setAll([]));
		const p = new URLSearchParams(location.search);
		if (p.get('kind')) setKinds(new Set(p.get('kind')!.split(',')));
		if (p.get('q')) setQ(p.get('q')!);
	}, [src]);

	const areas = useMemo(() => [...new Map((all ?? []).map((e) => [e.area, e.areaLabel])).entries()], [all]);
	const shown = useMemo(() => {
		const words = q.toLowerCase().split(/\s+/).filter(Boolean);
		return (all ?? []).filter(
			(e) => (!kinds.size || kinds.has(e.kind)) && (!area || e.area === area) && words.every((w) => e.text.includes(w) || e.page.toLowerCase().includes(w)),
		);
	}, [all, q, kinds, area]);

	if (!all) return <p className="conn-empty">Loading…</p>;
	const count = (k: string) => all.filter((e) => e.kind === k).length;

	return (
		<div className="gotcha-log not-content">
			<div className="gl-controls">
				<label className="field gl-search">
					<span className="field-label">Search</span>
					<input type="search" value={q} placeholder="e.g. NaN, LoRA init, padding…" onChange={(e) => setQ(e.target.value)} />
				</label>
				<label className="field">
					<span className="field-label">Area</span>
					<select value={area} onChange={(e) => setArea(e.target.value)}>
						<option value="">All areas</option>
						{areas.map(([id, label]) => (
							<option key={id} value={id}>
								{label}
							</option>
						))}
					</select>
				</label>
			</div>
			<div className="gl-kinds" role="group" aria-label="Filter by type">
				{KINDS.filter((k) => count(k.id)).map((k) => (
					<button
						key={k.id}
						type="button"
						className="chip-btn"
						aria-pressed={kinds.has(k.id)}
						onClick={() =>
							setKinds((s) => {
								const n = new Set(s);
								n.has(k.id) ? n.delete(k.id) : n.add(k.id);
								return n;
							})
						}
					>
						{k.label} <span className="pr-count">{count(k.id)}</span>
					</button>
				))}
			</div>
			<p className="gl-count" role="status">
				{shown.length} of {all.length} entries
			</p>
			<ul className="gl-list">
				{shown.map((e, i) => (
					<li key={i} className={`gl-item gl-${e.kind}`}>
						<div className="gl-head">
							<span className="gl-kind">{KINDS.find((k) => k.id === e.kind)?.label ?? e.kind}</span>
							<a href={e.url} className="gl-page">
								{e.page}
							</a>
							<span className="gl-area">{e.areaLabel}</span>
						</div>
						{e.title && <strong className="gl-title">{e.title}</strong>}
						<div className="gl-body" dangerouslySetInnerHTML={{ __html: e.html }} />
						{e.source && <p className="callout-source">Source: {e.source}</p>}
					</li>
				))}
			</ul>
		</div>
	);
}
