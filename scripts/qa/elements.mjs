// Usage: node scripts/qa/elements.mjs <outDir> <path> <width> <theme> <selector> [selector...]
import { chromium } from 'playwright';
import fs from 'node:fs';
const [outDir, path, width, theme, ...sels] = process.argv.slice(2);
const BASE = process.env.QA_BASE ?? 'http://localhost:4321';
const local = process.env.LOCALAPPDATA + '/ms-playwright/chromium-1243/chrome-win64/chrome.exe';
const browser = await chromium.launch(fs.existsSync(local) ? { executablePath: local } : {});
const ctx = await browser.newContext({ viewport: { width: Number(width), height: 900 }, colorScheme: theme });
await ctx.addInitScript((t) => { try { localStorage.setItem('starlight-theme', t); } catch {} }, theme);
const page = await ctx.newPage();
await page.goto(BASE + path, { waitUntil: 'networkidle' });
const h = await page.evaluate(() => document.body.scrollHeight);
for (let y = 0; y < h; y += 500) { await page.evaluate((yy) => window.scrollTo(0, yy), y); await page.waitForTimeout(50); }
await page.waitForTimeout(700);
let k = 0;
for (const s of sels) {
	const el = page.locator(s).first();
	if (!(await el.count())) { console.log('missing', s); continue; }
	await el.scrollIntoViewIfNeeded();
	await el.screenshot({ path: `${outDir}/el-${width}-${theme}-${k++}.png` });
}
await browser.close();
console.log('ok');
