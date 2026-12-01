// Usage: node scripts/qa/shoot.mjs <outDir> <path> [path...]
// Screenshots each path (desktop dark, desktop light, mobile 390px) and prints console errors.
import { chromium } from 'playwright';
const [outDir, ...paths] = process.argv.slice(2);
const BASE = process.env.QA_BASE ?? 'http://localhost:4321';
const exe = process.env.QA_CHROME ?? (await import('node:fs')).existsSync(process.env.LOCALAPPDATA + '/ms-playwright/chromium-1243/chrome-win64/chrome.exe') ? process.env.LOCALAPPDATA + '/ms-playwright/chromium-1243/chrome-win64/chrome.exe' : undefined;
const browser = await chromium.launch(exe ? { executablePath: exe } : {});
const errors = [];
for (const p of paths) {
	for (const [name, vp, theme] of [['desk-dark', { width: 1400, height: 1000 }, 'dark'], ['desk-light', { width: 1400, height: 1000 }, 'light'], ['mobile', { width: 390, height: 844 }, 'dark']]) {
		const ctx = await browser.newContext({ viewport: vp, colorScheme: theme });
		await ctx.addInitScript((t) => { try { localStorage.setItem('starlight-theme', t); } catch {} }, theme);
		const page = await ctx.newPage();
		page.on('console', (m) => m.type() === 'error' && errors.push(`${p} [${name}] ${m.text()}`));
		page.on('pageerror', (e) => errors.push(`${p} [${name}] pageerror ${e.message}`));
		await page.goto(BASE + p, { waitUntil: 'networkidle' });
		// scroll through so client:visible islands hydrate
		const h = await page.evaluate(() => document.body.scrollHeight);
		for (let y = 0; y < h; y += 600) { await page.evaluate((yy) => window.scrollTo(0, yy), y); await page.waitForTimeout(60); }
		await page.waitForTimeout(800);
		await page.evaluate(() => window.scrollTo(0, 0));
		const overflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 1);
		if (overflow) errors.push(`${p} [${name}] horizontal overflow: ${await page.evaluate(() => document.documentElement.scrollWidth)}px`);
		const file = `${outDir}/${p.replace(/\W+/g, '_')}-${name}.png`;
		await page.screenshot({ path: file, fullPage: true });
		await ctx.close();
	}
}
await browser.close();
console.log(errors.length ? errors.join('\n') : 'no console errors');
