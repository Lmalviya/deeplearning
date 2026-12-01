import { useEffect, useMemo, useRef, useState } from 'react';
import type { Simulation, SimulationLinkDatum, SimulationNodeDatum } from 'd3';

export interface GraphNoteNode {
	slug: string;
	url: string;
	title: string;
	description: string;
	tags: string[];
	area: string;
	areaLabel: string;
}

export interface GraphLink {
	source: string;
	target: string;
	kind: 'prerequisite' | 'related' | 'link' | 'mention';
}

interface Props {
	nodes: GraphNoteNode[];
	links: GraphLink[];
	/** Start with tag hubs visible. */
	showTags?: boolean;
	height?: number;
}

interface SimNode extends SimulationNodeDatum {
	id: string;
	kind: 'note' | 'tag';
	label: string;
	url?: string;
	description?: string;
	tag: string;
	degree: number;
}
interface SimLink extends SimulationLinkDatum<SimNode> {
	kind: GraphLink['kind'] | 'tag';
}

const PALETTE = 6; // --fn-cat-1 … --fn-cat-6

export default function KnowledgeGraph({ nodes, links: allLinks, showTags: initialTags = false, height = 560 }: Props) {
	const svgRef = useRef<SVGSVGElement>(null);
	const wrapRef = useRef<HTMLDivElement>(null);
	const [showTags, setShowTags] = useState(initialTags);
	const [showMentions, setShowMentions] = useState(true);
	const links = useMemo(() => (showMentions ? allLinks : allLinks.filter((l) => l.kind !== 'mention')), [allLinks, showMentions]);
	const [hovered, setHovered] = useState<SimNode | null>(null);
	const [ready, setReady] = useState(false);
	const zoomApi = useRef<{ reset: () => void; zoomBy: (k: number) => void } | null>(null);

	// Colour each note by its area (Foundations, Transformers, …), in learning order.
	const primaryTag = useMemo(() => new Map(nodes.map((n) => [n.slug, n.areaLabel])), [nodes]);
	const tagColor = useMemo(() => {
		const areas: string[] = [];
		nodes.forEach((n) => !areas.includes(n.areaLabel) && areas.push(n.areaLabel));
		return new Map(areas.map((t, i) => [t, `var(--fn-cat-${(i % PALETTE) + 1})`]));
	}, [nodes]);

	useEffect(() => {
		let sim: Simulation<SimNode, SimLink> | undefined;
		let cancelled = false;
		const svgEl = svgRef.current;
		const wrap = wrapRef.current;
		if (!svgEl || !wrap) return;

		import('d3').then((d3) => {
			if (cancelled) return;
			const width = wrap.clientWidth || 800;
			const h = height;

			const degree = new Map<string, number>();
			links.forEach((l) => {
				degree.set(l.source, (degree.get(l.source) ?? 0) + 1);
				degree.set(l.target, (degree.get(l.target) ?? 0) + 1);
			});

			const simNodes: SimNode[] = nodes.map((n) => ({
				id: n.slug,
				kind: 'note',
				label: n.title,
				url: n.url,
				description: n.description,
				tag: primaryTag.get(n.slug) ?? 'untagged',
				degree: degree.get(n.slug) ?? 0,
			}));
			const simLinks: SimLink[] = links.map((l) => ({ source: l.source, target: l.target, kind: l.kind }));

			if (showTags) {
				const tagSet = new Set(nodes.flatMap((n) => n.tags));
				tagSet.forEach((t) => {
					const members = nodes.filter((n) => n.tags.includes(t));
					simNodes.push({ id: `tag:${t}`, kind: 'tag', label: `#${t}`, tag: t, degree: members.length });
					members.forEach((m) => simLinks.push({ source: `tag:${t}`, target: m.slug, kind: 'tag' }));
				});
			}

			const svg = d3.select(svgEl);
			svg.selectAll('*').remove();
			svg.attr('viewBox', `0 0 ${width} ${h}`);

			const defs = svg.append('defs');
			defs
				.append('marker')
				.attr('id', 'kg-arrow')
				.attr('viewBox', '0 -4 8 8')
				.attr('refX', 8)
				.attr('markerWidth', 7)
				.attr('markerHeight', 7)
				.attr('orient', 'auto')
				.append('path')
				.attr('d', 'M0,-4L8,0L0,4')
				.attr('class', 'kg-arrowhead');

			const root = svg.append('g');
			const zoom = d3
				.zoom<SVGSVGElement, unknown>()
				.scaleExtent([0.3, 4])
				.on('zoom', (e) => root.attr('transform', e.transform.toString()));
			svg.call(zoom).on('dblclick.zoom', null);
			zoomApi.current = {
				reset: () => svg.transition().duration(400).call(zoom.transform, d3.zoomIdentity),
				zoomBy: (k) => svg.transition().duration(250).call(zoom.scaleBy, k),
			};

			const radius = (d: SimNode) => (d.kind === 'tag' ? 4 + Math.sqrt(d.degree) * 1.5 : 5 + Math.sqrt(d.degree) * 2.4);

			const link = root
				.append('g')
				.selectAll('line')
				.data(simLinks)
				.join('line')
				.attr('class', (d) => `kg-link kg-kind-${d.kind}`)
				.attr('marker-end', (d) => (d.kind === 'prerequisite' ? 'url(#kg-arrow)' : null));

			const node = root
				.append('g')
				.selectAll<SVGGElement, SimNode>('g')
				.data(simNodes)
				.join('g')
				.attr('class', (d) => `kg-node kg-node-${d.kind}`);

			// Notes are real links: native keyboard focus + Enter, middle-click etc.
			const noteAnchors = node
				.filter((d) => d.kind === 'note')
				.append('a')
				.attr('href', (d) => d.url!)
				.attr('aria-label', (d) => `${d.label}: ${d.description}`);
			noteAnchors
				.append('circle')
				.attr('r', radius)
				.style('fill', (d) => `color-mix(in oklab, ${tagColor.get(d.tag)} 26%, var(--fn-surface))`)
				.style('stroke', (d) => tagColor.get(d.tag) ?? 'var(--fn-accent)');
			noteAnchors
				.append('text')
				.attr('class', (d) => (d.degree >= 8 ? 'kg-label' : 'kg-label kg-label-minor'))
				.attr('text-anchor', 'middle')
				.attr('dy', (d) => radius(d) + 16)
				.text((d) => d.label);

			const tagNodes = node.filter((d) => d.kind === 'tag');
			tagNodes.append('circle').attr('r', radius);
			tagNodes
				.append('text')
				.attr('class', 'kg-tag-label')
				.attr('text-anchor', 'middle')
				.attr('dy', (d) => radius(d) + 12)
				.text((d) => d.label);

			const neighbours = new Map<string, Set<string>>();
			simLinks.forEach((l) => {
				const s = typeof l.source === 'string' ? l.source : (l.source as SimNode).id;
				const t = typeof l.target === 'string' ? l.target : (l.target as SimNode).id;
				if (!neighbours.has(s)) neighbours.set(s, new Set());
				if (!neighbours.has(t)) neighbours.set(t, new Set());
				neighbours.get(s)!.add(t);
				neighbours.get(t)!.add(s);
			});
			const focus = (d: SimNode | null) => {
				setHovered(d && d.kind === 'note' ? d : null);
				const near = d ? neighbours.get(d.id) ?? new Set() : null;
				node.classed('is-dim', (n) => Boolean(near && n.id !== d!.id && !near.has(n.id)));
				link.classed('is-dim', (l) => Boolean(d && (l.source as SimNode).id !== d.id && (l.target as SimNode).id !== d.id));
			};
			node.on('pointerenter', (_, d) => focus(d)).on('pointerleave', () => focus(null));
			noteAnchors.on('focus', (_, d) => focus(d)).on('blur', () => focus(null));

			sim = d3
				.forceSimulation(simNodes)
				.force(
					'link',
					d3
						.forceLink<SimNode, SimLink>(simLinks)
						.id((d) => d.id)
						.distance((l) => (l.kind === 'tag' ? 60 : l.kind === 'mention' ? 110 : 80))
						.strength((l) => (l.kind === 'tag' ? 0.3 : l.kind === 'mention' ? 0.08 : 0.5)),
				)
				.force('charge', d3.forceManyBody<SimNode>().strength((d) => (d.kind === 'tag' ? -90 : -170)))
				.force('center', d3.forceCenter(width / 2, h / 2))
				.force('collide', d3.forceCollide<SimNode>().radius((d) => radius(d) + 6))
				.force('x', d3.forceX(width / 2).strength(0.04))
				.force('y', d3.forceY(h / 2).strength(0.06));

			const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

			const ticked = () => {
				link
					.attr('x1', (d) => (d.source as SimNode).x!)
					.attr('y1', (d) => (d.source as SimNode).y!)
					.attr('x2', (d) => {
						const s = d.source as SimNode;
						const t = d.target as SimNode;
						if (d.kind !== 'prerequisite') return t.x!;
						const dist = Math.hypot(t.x! - s.x!, t.y! - s.y!) || 1;
						return t.x! - ((t.x! - s.x!) / dist) * (radius(t) + 3);
					})
					.attr('y2', (d) => {
						const s = d.source as SimNode;
						const t = d.target as SimNode;
						if (d.kind !== 'prerequisite') return t.y!;
						const dist = Math.hypot(t.x! - s.x!, t.y! - s.y!) || 1;
						return t.y! - ((t.y! - s.y!) / dist) * (radius(t) + 3);
					});
				node.attr('transform', (d) => `translate(${d.x},${d.y})`);
			};

			if (reduce) {
				sim.stop();
				for (let i = 0; i < 300; i++) sim.tick();
				ticked();
			} else {
				sim.on('tick', ticked);
			}

			const drag = d3
				.drag<SVGGElement, SimNode>()
				.on('start', (e, d) => {
					if (!e.active && !reduce) sim!.alphaTarget(0.25).restart();
					d.fx = d.x;
					d.fy = d.y;
				})
				.on('drag', (e, d) => {
					d.fx = e.x;
					d.fy = e.y;
					if (reduce) {
						d.x = e.x;
						d.y = e.y;
						ticked();
					}
				})
				.on('end', (e, d) => {
					if (!e.active) sim!.alphaTarget(0);
					d.fx = null;
					d.fy = null;
				});
			node.call(drag);
			setReady(true);
		});

		return () => {
			cancelled = true;
			sim?.stop();
		};
	}, [nodes, links, showTags, height, tagColor, primaryTag]);

	return (
		<figure className="viz kg not-content">
			<div className="viz-controls">
				<label className="toggle">
					<input type="checkbox" checked={showTags} onChange={(e) => setShowTags(e.target.checked)} />
					<span className="toggle-ui" aria-hidden="true" />
					Show tag hubs
				</label>
				<label className="toggle">
					<input type="checkbox" checked={showMentions} onChange={(e) => setShowMentions(e.target.checked)} />
					<span className="toggle-ui" aria-hidden="true" />
					Show concept mentions
				</label>
				<div className="chip-group" role="group" aria-label="Zoom">
					<button type="button" className="chip" onClick={() => zoomApi.current?.zoomBy(1.3)} aria-label="Zoom in">
						+
					</button>
					<button type="button" className="chip" onClick={() => zoomApi.current?.zoomBy(1 / 1.3)} aria-label="Zoom out">
						−
					</button>
					<button type="button" className="chip" onClick={() => zoomApi.current?.reset()}>
						Reset view
					</button>
				</div>
			</div>
			<div className="kg-canvas" ref={wrapRef} style={{ height }}>
				{!ready && <p className="kg-loading">Drawing graph…</p>}
				<svg ref={svgRef} role="group" aria-label="Knowledge graph of notes. Each note is a link." />
				<div className="kg-hover" aria-hidden="true" data-visible={hovered ? '' : undefined}>
					{hovered && (
						<>
							<strong>{hovered.label}</strong>
							<span>{hovered.description}</span>
						</>
					)}
				</div>
			</div>
			<div className="kg-legend">
				<ul aria-label="Node colour: area">
					{[...tagColor].map(([t, c]) => (
						<li key={t}>
							<span className="kg-swatch" style={{ background: c }} />{t}
						</li>
					))}
				</ul>
				<ul aria-label="Edge types">
					<li>
						<span className="kg-edge kg-edge-prerequisite" /> prerequisite
					</li>
					<li>
						<span className="kg-edge kg-edge-related" /> related
					</li>
					<li>
						<span className="kg-edge kg-edge-link" /> linked in text
					</li>
					<li>
						<span className="kg-edge kg-edge-mention" /> mentions concept
					</li>
				</ul>
				<p className="kg-help">Scroll or pinch to zoom, drag to pan or move nodes, click a note to open it.</p>
			</div>
		</figure>
	);
}
