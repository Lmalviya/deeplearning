import { useCallback, useEffect, useRef, useState } from 'react';
import type { EditorView } from '@codemirror/view';
import { isPyodideLoaded, runPython, type RunResult } from '../lib/pyodide';

interface Props {
	/** Initial Python source. Import a .py file with `?raw` or pass a string. */
	code: string;
	/** Shown in the toolbar, e.g. a file name. */
	title?: string;
	/** Accessible label for the editor. */
	label?: string;
	/** Max editor height in px before it scrolls. */
	maxHeight?: number;
}

type Status = 'idle' | 'loading' | 'running' | 'done' | 'error';

/** Loads CodeMirror lazily (client only) and returns a mounted editor. */
async function createEditor(parent: HTMLElement, doc: string, label: string, onRun: () => void) {
	const [{ EditorView, keymap, lineNumbers, highlightActiveLine, highlightActiveLineGutter, drawSelection }, state, cmds, lang, py, hl] =
		await Promise.all([
			import('@codemirror/view'),
			import('@codemirror/state'),
			import('@codemirror/commands'),
			import('@codemirror/language'),
			import('@codemirror/lang-python'),
			import('@lezer/highlight'),
		]);
	const { tags: t } = hl;
	const highlight = lang.HighlightStyle.define([
		{ tag: [t.keyword, t.controlKeyword, t.definitionKeyword, t.moduleKeyword], color: 'var(--cm-keyword)' },
		{ tag: [t.string, t.special(t.string)], color: 'var(--cm-string)' },
		{ tag: [t.number, t.bool, t.null], color: 'var(--cm-number)' },
		{ tag: [t.comment, t.lineComment], color: 'var(--cm-comment)', fontStyle: 'italic' },
		{ tag: [t.function(t.variableName), t.function(t.propertyName)], color: 'var(--cm-function)' },
		{ tag: [t.definition(t.variableName), t.className], color: 'var(--cm-definition)' },
		{ tag: [t.operator, t.punctuation], color: 'var(--cm-operator)' },
		{ tag: t.propertyName, color: 'var(--cm-property)' },
		{ tag: t.self, color: 'var(--cm-keyword)', fontStyle: 'italic' },
	]);
	const theme = EditorView.theme({
		'&': { backgroundColor: 'transparent', color: 'var(--fn-text)' },
		'.cm-content': { caretColor: 'var(--fn-accent)', fontFamily: 'var(--fn-font-mono)' },
		'.cm-gutters': { backgroundColor: 'transparent', color: 'var(--fn-muted)', border: 'none' },
		'.cm-activeLine': { backgroundColor: 'color-mix(in oklab, var(--fn-accent) 6%, transparent)' },
		'.cm-activeLineGutter': { backgroundColor: 'transparent', color: 'var(--fn-text)' },
		'&.cm-focused .cm-cursor': { borderLeftColor: 'var(--fn-accent)' },
		'.cm-selectionBackground, &.cm-focused .cm-selectionBackground, ::selection': {
			backgroundColor: 'color-mix(in oklab, var(--fn-accent) 28%, transparent) !important',
		},
		'&.cm-focused .cm-matchingBracket': { backgroundColor: 'color-mix(in oklab, var(--fn-accent) 22%, transparent)' },
	});
	return new EditorView({
		parent,
		state: state.EditorState.create({
			doc,
			extensions: [
				lineNumbers(),
				highlightActiveLine(),
				highlightActiveLineGutter(),
				drawSelection(),
				cmds.history(),
				lang.indentOnInput(),
				lang.bracketMatching(),
				state.EditorState.tabSize.of(4),
				lang.indentUnit.of('    '),
				keymap.of([
					{ key: 'Mod-Enter', preventDefault: true, run: () => (onRun(), true) },
					...cmds.defaultKeymap,
					...cmds.historyKeymap,
					cmds.indentWithTab,
				]),
				py.python(),
				lang.syntaxHighlighting(highlight),
				theme,
				EditorView.contentAttributes.of({ 'aria-label': label }),
			],
		}),
	});
}

export default function CodeRunner({ code, title = 'main.py', label, maxHeight = 520 }: Props) {
	const hostRef = useRef<HTMLDivElement>(null);
	const viewRef = useRef<EditorView | null>(null);
	const runRef = useRef<() => void>(() => {});
	const [ready, setReady] = useState(false);
	const [status, setStatus] = useState<Status>('idle');
	const [result, setResult] = useState<RunResult | null>(null);
	const [copied, setCopied] = useState(false);
	const source = code.replace(/\s+$/, '') + '\n';

	useEffect(() => {
		let cancelled = false;
		if (!hostRef.current) return;
		createEditor(hostRef.current, source, label ?? `Python editor: ${title}`, () => runRef.current()).then((view) => {
			if (cancelled) return view.destroy();
			viewRef.current = view;
			setReady(true);
		});
		return () => {
			cancelled = true;
			viewRef.current?.destroy();
			viewRef.current = null;
		};
		// eslint-disable-next-line react-hooks/exhaustive-deps
	}, []);

	const run = useCallback(async () => {
		if (status === 'loading' || status === 'running') return;
		const text = viewRef.current?.state.doc.toString() ?? source;
		setStatus(isPyodideLoaded() ? 'running' : 'loading');
		try {
			const r = await runPython(text);
			setResult(r);
			setStatus(r.error ? 'error' : 'done');
		} catch (e) {
			setResult({
				stdout: '',
				stderr: '',
				error: `Couldn't load Python. Check your connection and press Run again.\n(${e instanceof Error ? e.message : String(e)})`,
				ms: 0,
			});
			setStatus('error');
		}
	}, [status, source]);
	runRef.current = run;

	function reset() {
		const view = viewRef.current;
		if (view) view.dispatch({ changes: { from: 0, to: view.state.doc.length, insert: source } });
		setResult(null);
		setStatus('idle');
	}

	async function copy() {
		const text = viewRef.current?.state.doc.toString() ?? source;
		try {
			await navigator.clipboard.writeText(text);
			setCopied(true);
			window.setTimeout(() => setCopied(false), 1600);
		} catch {
			setCopied(false);
		}
	}

	const busy = status === 'loading' || status === 'running';

	return (
		<div className="runner not-content" data-status={status}>
			<div className="runner-bar">
				<span className="runner-title">
					<span className="runner-lang" aria-hidden="true">
						py
					</span>
					{title}
				</span>
				<div className="runner-actions">
					<button type="button" className="btn btn-icon" onClick={copy} aria-label="Copy code">
						{copied ? 'Copied' : 'Copy'}
					</button>
					<button type="button" className="btn btn-icon" onClick={reset} aria-label="Reset code and output">
						Reset
					</button>
					<button
						type="button"
						className="btn btn-run"
						onClick={run}
						disabled={busy}
						aria-label="Run code (Ctrl or Cmd + Enter)"
						title="Run (Ctrl/⌘ + Enter)"
					>
						{busy ? <span className="spinner" aria-hidden="true" /> : <span aria-hidden="true">▶</span>}
						Run
					</button>
				</div>
			</div>

			<div className="runner-editor" style={{ maxHeight }}>
				<div ref={hostRef} />
				{!ready && (
					<pre className="runner-fallback" aria-hidden="true">
						<code>{source}</code>
					</pre>
				)}
			</div>

			<div className="runner-output" aria-live="polite">
				{status === 'idle' && !result && (
					<p className="runner-placeholder">
						Press <kbd>Run</kbd> or <kbd>Ctrl/⌘</kbd> + <kbd>Enter</kbd> to execute in your browser (NumPy included).
					</p>
				)}
				{status === 'loading' && <p className="runner-placeholder">Loading Python… (about 10 s the first time)</p>}
				{status === 'running' && <p className="runner-placeholder">Running…</p>}
				{result && !busy && (
					<>
						{result.stdout && <pre className="out-stdout">{result.stdout.replace(/\n$/, '')}</pre>}
						{result.stderr && <pre className="out-stderr">{result.stderr.replace(/\n$/, '')}</pre>}
						{result.error && (
							<pre className="out-error" role="alert">
								{result.error}
							</pre>
						)}
						{!result.stdout && !result.stderr && !result.error && (
							<p className="runner-placeholder">Finished with no output. Add a print() to see values.</p>
						)}
						<p className="runner-meta">
							{result.error ? 'Failed' : 'Finished'} in {result.ms < 1000 ? `${Math.round(result.ms)} ms` : `${(result.ms / 1000).toFixed(1)} s`}
						</p>
					</>
				)}
			</div>
		</div>
	);
}
