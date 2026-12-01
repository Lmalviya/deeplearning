import { useId, useState, type ReactNode } from 'react';
import { AnimatePresence, motion, useReducedMotion } from 'motion/react';
import CodeRunner from './CodeRunner';
import { inlineMarkup } from '../lib/inline-markup';

interface Props {
	title?: string;
	/** Starter code the reader edits. */
	starter: string;
	/** Revealed one at a time. Supports `code`, **bold** and $math$. */
	hints?: string[];
	/** Reference solution, runnable once revealed. */
	solution: string;
	/** Task description (MDX children). */
	children?: ReactNode;
}

function Reveal({ open, children }: { open: boolean; children: ReactNode }) {
	const reduce = useReducedMotion();
	return (
		<AnimatePresence initial={false}>
			{open && (
				<motion.div
					className="reveal"
					initial={reduce ? { opacity: 0 } : { height: 0, opacity: 0 }}
					animate={reduce ? { opacity: 1 } : { height: 'auto', opacity: 1 }}
					exit={reduce ? { opacity: 0 } : { height: 0, opacity: 0 }}
					transition={{ duration: reduce ? 0 : 0.28, ease: [0.2, 0.7, 0.2, 1] }}
					style={{ overflow: 'hidden' }}
				>
					{children}
				</motion.div>
			)}
		</AnimatePresence>
	);
}

export default function Exercise({ title = 'Exercise', starter, hints = [], solution, children }: Props) {
	const [shownHints, setShownHints] = useState(0);
	const [showSolution, setShowSolution] = useState(false);
	const id = useId();

	return (
		<section className="exercise not-content" aria-labelledby={`${id}-title`}>
			<header className="exercise-head">
				<span className="exercise-icon" aria-hidden="true">
					<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
						<path d="M8 6 3 12l5 6M16 6l5 6-5 6" />
					</svg>
				</span>
				<h3 id={`${id}-title`} className="exercise-title">
					{title}
				</h3>
			</header>
			<div className="exercise-prompt">{children}</div>
			<CodeRunner code={starter} title="exercise.py" label={`${title}: your solution`} />

			<div className="exercise-controls">
				{hints.length > 0 && (
					<button
						type="button"
						className="btn"
						onClick={() => setShownHints((n) => Math.min(n + 1, hints.length))}
						disabled={shownHints >= hints.length}
						aria-controls={`${id}-hints`}
					>
						{shownHints === 0
							? 'Show hint'
							: shownHints < hints.length
								? `Show hint ${shownHints + 1} of ${hints.length}`
								: 'All hints shown'}
					</button>
				)}
				<button
					type="button"
					className="btn"
					aria-expanded={showSolution}
					aria-controls={`${id}-solution`}
					onClick={() => setShowSolution((s) => !s)}
				>
					{showSolution ? 'Hide solution' : 'Show solution'}
				</button>
			</div>

			<div id={`${id}-hints`}>
				<Reveal open={shownHints > 0}>
					<ol className="exercise-hints">
						{hints.slice(0, shownHints).map((h, i) => (
							<motion.li
								key={i}
								initial={{ opacity: 0 }}
								animate={{ opacity: 1 }}
								dangerouslySetInnerHTML={{ __html: inlineMarkup(h) }}
							/>
						))}
					</ol>
				</Reveal>
			</div>

			<div id={`${id}-solution`}>
				<Reveal open={showSolution}>
					<div className="exercise-solution">
						<CodeRunner code={solution} title="solution.py" label={`${title}: reference solution`} />
					</div>
				</Reveal>
			</div>
		</section>
	);
}
