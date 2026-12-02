/**
 * One Pyodide instance per page, shared by every CodeRunner. It is fetched
 * from the CDN only the first time someone presses Run.
 */
const PYODIDE_VERSION = '314.0.8';
const INDEX_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;

export interface PyodideLike {
	loadPackage(names: string | string[]): Promise<unknown>;
	loadPackagesFromImports(code: string): Promise<unknown>;
	runPythonAsync(code: string, options?: { globals?: unknown }): Promise<unknown>;
	setStdout(opts: { batched: (s: string) => void }): void;
	setStderr(opts: { batched: (s: string) => void }): void;
	globals: { get(name: string): any };
}

let instance: Promise<PyodideLike> | null = null;

export function isPyodideLoaded(): boolean {
	return instance !== null;
}

export function getPyodide(): Promise<PyodideLike> {
	if (!instance) {
		instance = (async () => {
			const mod = await import(/* @vite-ignore */ `${INDEX_URL}pyodide.mjs`);
			const py: PyodideLike = await mod.loadPyodide({ indexURL: INDEX_URL });
			await py.loadPackage('numpy');
			return py;
		})();
		// Allow a retry if the network failed.
		instance.catch(() => {
			instance = null;
		});
	}
	return instance;
}

export interface RunResult {
	stdout: string;
	stderr: string;
	error: string | null;
	ms: number;
}

let queue: Promise<unknown> = Promise.resolve();

/** Run code in a fresh namespace. Runs are serialised because stdout is global. */
export function runPython(code: string): Promise<RunResult> {
	const job = queue.then(async () => {
		const py = await getPyodide();
		let stdout = '';
		let stderr = '';
		py.setStdout({ batched: (s) => (stdout += s + '\n') });
		py.setStderr({ batched: (s) => (stderr += s + '\n') });
		// Load any Pyodide-provided packages the snippet imports (scipy, scikit-learn, …).
		try {
			await py.loadPackagesFromImports(code);
		} catch {
			/* unknown packages surface as a normal ImportError below */
		}
		const globals = py.globals.get('dict')();
		const t0 = performance.now();
		try {
			await py.runPythonAsync(code, { globals });
			return { stdout, stderr, error: null, ms: performance.now() - t0 };
		} catch (e) {
			const msg = e instanceof Error ? e.message : String(e);
			return { stdout, stderr, error: cleanTraceback(msg), ms: performance.now() - t0 };
		} finally {
			globals.destroy?.();
		}
	});
	queue = job.catch(() => undefined);
	return job;
}

/** Drop Pyodide's internal frames so the traceback starts at the user's code. */
function cleanTraceback(msg: string): string {
	const lines = msg.split('\n');
	const start = lines.findIndex((l) => l.includes('File "<exec>"'));
	if (start <= 0) return msg.trim();
	return ['Traceback (most recent call last):', ...lines.slice(start)].join('\n').trim();
}
