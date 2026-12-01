import { useEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react';
import { motion, useReducedMotion } from 'motion/react';
import { inlineMarkup } from '../lib/inline-markup';
import { readJSON, writeJSON } from '../lib/storage';

export interface Card {
	q: string;
	a: string;
}

interface Props {
	/** Storage namespace, usually the note slug. */
	deck: string;
	cards: Card[];
}

type Verdict = 'known' | 'again';

export default function Flashcards({ deck, cards }: Props) {
	const storageKey = `fn:cards:${deck}`;
	const [i, setI] = useState(0);
	const [flipped, setFlipped] = useState(false);
	const [verdicts, setVerdicts] = useState<Record<number, Verdict>>({});
	const reduce = useReducedMotion();
	const cardRef = useRef<HTMLDivElement>(null);

	useEffect(() => setVerdicts(readJSON(storageKey, {})), [storageKey]);

	const html = useMemo(() => cards.map((c) => ({ q: inlineMarkup(c.q), a: inlineMarkup(c.a) })), [cards]);
	const known = Object.values(verdicts).filter((v) => v === 'known').length;
	const again = Object.values(verdicts).filter((v) => v === 'again').length;

	function go(next: number) {
		setFlipped(false);
		setI((next + cards.length) % cards.length);
	}

	function judge(v: Verdict) {
		const next = { ...verdicts, [i]: v };
		setVerdicts(next);
		writeJSON(storageKey, next);
		go(i + 1);
		cardRef.current?.focus();
	}

	function reset() {
		setVerdicts({});
		writeJSON(storageKey, {});
		go(0);
	}

	function onKey(e: KeyboardEvent) {
		if (e.key === ' ' || e.key === 'Enter') {
			e.preventDefault();
			setFlipped((f) => !f);
		} else if (e.key === 'ArrowRight') go(i + 1);
		else if (e.key === 'ArrowLeft') go(i - 1);
	}

	const v = verdicts[i];
	const flipTransition = { duration: reduce ? 0 : 0.5, ease: [0.2, 0.7, 0.2, 1] as const };

	return (
		<div className="flashcards not-content">
			<div className="fc-progress" aria-hidden="true">
				{cards.map((_, k) => (
					<span
						key={k}
						className={`fc-dot${k === i ? ' is-current' : ''}${verdicts[k] ? ` is-${verdicts[k]}` : ''}`}
					/>
				))}
			</div>

			<div className="fc-stage">
				<div
					ref={cardRef}
					className="fc-card"
					role="button"
					tabIndex={0}
					aria-pressed={flipped}
					aria-label={`Card ${i + 1} of ${cards.length}. ${flipped ? 'Showing answer' : 'Showing question'}. Press space to flip.`}
					onClick={() => setFlipped((f) => !f)}
					onKeyDown={onKey}
				>
					<motion.div
						className="fc-inner"
						animate={reduce ? {} : { rotateY: flipped ? 180 : 0 }}
						transition={flipTransition}
						data-flipped={flipped ? '' : undefined}
					>
						<div className="fc-face fc-front" aria-hidden={flipped}>
							<span className="fc-side">Question {i + 1}</span>
							<div className="fc-text" dangerouslySetInnerHTML={{ __html: html[i].q }} />
							<span className="fc-cue">Click or press space to reveal</span>
						</div>
						<div className="fc-face fc-back" aria-hidden={!flipped}>
							<span className="fc-side">Answer</span>
							<div className="fc-text" dangerouslySetInnerHTML={{ __html: html[i].a }} />
						</div>
					</motion.div>
				</div>
			</div>

			<div className="fc-controls">
				<button type="button" className="btn btn-icon" onClick={() => go(i - 1)} aria-label="Previous card">
					←
				</button>
				<span className="fc-count" aria-live="polite">
					{i + 1} / {cards.length}
					{v && <span className={`fc-verdict is-${v}`}>{v === 'known' ? 'got it' : 'review again'}</span>}
				</span>
				<button type="button" className="btn btn-icon" onClick={() => go(i + 1)} aria-label="Next card">
					→
				</button>
			</div>

			<div className="fc-judge">
				<button type="button" className="btn btn-again" onClick={() => judge('again')}>
					Review again
				</button>
				<button type="button" className="btn btn-known" onClick={() => judge('known')}>
					Got it
				</button>
			</div>

			<p className="fc-summary">
				{known} got it · {again} to review
				{known + again > 0 && (
					<button type="button" className="link-btn" onClick={reset}>
						Reset deck
					</button>
				)}
			</p>
		</div>
	);
}
