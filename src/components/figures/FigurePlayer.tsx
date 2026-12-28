import { useEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react';
import { inlineMarkup } from '../../lib/inline-markup';
import type { Scene } from './kit';

export interface FigureProps {
	image: { src: string; width: number; height: number };
	alt: string;
}

/**
 * One figure of a note, shown as an animation (default) or as the original image.
 * Plays once when it scrolls into view; with reduced motion it stays paused on the full picture.
 */
export default function FigurePlayer({ scene, image, alt }: FigureProps & { scene: Scene }) {
	const last = scene.caps.length - 1;
	const [view, setView] = useState<'animation' | 'image'>('animation');
	const [step, setStep] = useState(last);
	const [playing, setPlaying] = useState(false);
	const [inView, setInView] = useState(false);
	const root = useRef<HTMLElement>(null);
	const started = useRef(false);

	useEffect(() => {
		const el = root.current;
		if (!el) return;
		const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
		const io = new IntersectionObserver(
			([e]) => {
				setInView(e.isIntersecting);
				if (e.isIntersecting && !started.current && !reduce) {
					started.current = true;
					setStep(0);
					setPlaying(true);
				}
			},
			{ threshold: 0.35 },
		);
		io.observe(el);
		return () => io.disconnect();
	}, []);

	const running = playing && inView && view === 'animation';
	const seconds = Array.isArray(scene.dur) ? (scene.dur[step] ?? 3) : (scene.dur ?? 3);
	useEffect(() => {
		if (!running) return;
		const t = window.setTimeout(() => (step >= last ? setPlaying(false) : setStep(step + 1)), seconds * 1000);
		return () => window.clearTimeout(t);
	}, [running, step, last, seconds]);

	const go = (n: number) => {
		started.current = true;
		setPlaying(false);
		setStep(Math.max(0, Math.min(last, n)));
	};
	const play = () => {
		started.current = true;
		if (playing) return setPlaying(false);
		if (step >= last) setStep(0);
		setPlaying(true);
	};
	const replay = () => {
		started.current = true;
		setStep(0);
		setPlaying(true);
	};
	const onKey = (e: KeyboardEvent) => {
		if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
		e.preventDefault();
		go(step + (e.key === 'ArrowRight' ? 1 : -1));
	};

	const caption = useMemo(() => inlineMarkup(scene.caps[step]), [scene, step]);

	return (
		<figure className="viz figp not-content" ref={root}>
			<div className="figp-top">
				<div className="figp-switch" role="group" aria-label="Figure view">
					<button type="button" aria-pressed={view === 'animation'} onClick={() => setView('animation')}>
						Animation
					</button>
					<button type="button" aria-pressed={view === 'image'} onClick={() => setView('image')}>
						Image
					</button>
				</div>
				{view === 'animation' && (
					<span className="figp-count num">
						{step + 1} / {last + 1}
					</span>
				)}
			</div>

			{view === 'image' ? (
				<a className="figp-image no-preview" href={image.src} target="_blank" rel="noopener">
					<img src={image.src} width={image.width} height={image.height} alt={alt} loading="lazy" />
				</a>
			) : (
				<>
					<div className="figp-stage" tabIndex={0} onKeyDown={onKey} role="group" aria-label="Animation. Use the left and right arrow keys to change step.">
						<svg viewBox={`0 0 ${scene.w} ${scene.h}`} role="img" aria-label={alt}>
							<defs>
								<pattern id="fk-hatch" width="10" height="10" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
									<line x1="0" y1="0" x2="0" y2="10" stroke="var(--fn-muted)" strokeOpacity="0.45" strokeWidth="2" />
								</pattern>
							</defs>
							{scene.draw(step)}
						</svg>
					</div>
					<p className="figp-cap" aria-live={playing ? 'off' : 'polite'} dangerouslySetInnerHTML={{ __html: caption }} />
					<div className="stepper-controls">
						<button type="button" className="btn" onClick={() => go(step - 1)} disabled={step === 0} aria-label="Previous step">
							← Prev
						</button>
						<button type="button" className="btn btn-primary" onClick={play}>
							{playing ? 'Pause' : 'Play'}
						</button>
						<button type="button" className="btn" onClick={() => go(step + 1)} disabled={step === last} aria-label="Next step">
							Next →
						</button>
						<button type="button" className="btn btn-ghost" onClick={replay}>
							Replay
						</button>
						<div className="stepper-progress" aria-hidden="true">
							<span style={{ transform: `scaleX(${(step + 1) / (last + 1)})`, transition: 'transform 0.35s' }} />
						</div>
					</div>
				</>
			)}
		</figure>
	);
}
