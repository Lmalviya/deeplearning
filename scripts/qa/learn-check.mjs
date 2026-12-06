// Usage: node scripts/qa/learn-check.mjs <outDir> <path>
// Checks a `format: learn` page: screenshots of key parts, hover-card race,
// new-tab links, sidebar ticks and quick-revise visibility.
import { chromium } from 'playwright';
import fs from 'node:fs';
const [outDir, path] = process.argv.slice(2);
const BASE = process.env.QA_BASE ?? 'http://localhost:4321';
const local = process.env.LOCALAPPDATA + '/ms-playwright/chromium-1243/chrome-win64/chrome.exe';
const browser = await chromium.launch(fs.existsSync(local) ? { executablePath: local } : {});
const ctx = await browser.newContext({ viewport: { width: 1400, height: 950 } });
const page = await ctx.newPage();
const errors = [];
page.on('pageerror', (e) => errors.push('pageerror ' + e.message));
page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
const results = [];
const check = (name, ok, extra = '') => results.push(`${ok ? 'PASS' : 'FAIL'}  ${name}${extra ? '  (' + extra + ')' : ''}`);

await page.goto(BASE + path, { waitUntil: 'networkidle' });
await page.screenshot({ path: `${outDir}/1-top.png` });

// Hover race: first hover, leave before previews.json can load.
await page.route('**/previews.json', async (r) => {
	await new Promise((res) => setTimeout(res, 600));
	await r.continue();
});
const link = page.locator('.sl-markdown-content > p a.concept-link:visible').first();
await link.scrollIntoViewIfNeeded();
await link.hover();
await page.mouse.move(5, 900);
await page.waitForTimeout(1200);
check('hover card closes when pointer leaves before data loads', await page.locator('#fn-link-preview').isHidden());
await page.unroute('**/previews.json');

// Normal hover shows, leaving hides.
await link.hover();
await page.waitForTimeout(500);
const shown = await page.locator('#fn-link-preview').isVisible();
await page.mouse.move(5, 900);
await page.waitForTimeout(400);
check('hover card shows on hover and hides on leave', shown && (await page.locator('#fn-link-preview').isHidden()), `shown=${shown}`);

// New tab links.
check('internal content links open in a new tab', (await link.getAttribute('target')) === '_blank');

// Mouse click focus must not leave a card open after returning.
await link.focus(); // programmatic focus without keyboard: not :focus-visible after a click
await page.mouse.move(5, 900);
await page.evaluate(() => window.dispatchEvent(new Event('blur')));
await page.waitForTimeout(300);
check('no card after window blur', await page.locator('#fn-link-preview').isHidden());

// Sidebar ticks.
const box = page.locator('#starlight__sidebar input.sb-check:visible').first();
const nBoxes = await page.locator('#starlight__sidebar input.sb-check').count();
check('sidebar tick box present', nBoxes > 0, `${nBoxes} box(es)`);
if (nBoxes) {
	await box.check();
	await page.reload({ waitUntil: 'networkidle' });
	check('tick persists after reload', await page.locator('#starlight__sidebar input.sb-check:visible').first().isChecked());
	const revised = await page.evaluate(() => Object.keys(localStorage).filter((k) => k.startsWith('fn:revised:')));
	check('tick records the page as revised', revised.length > 0, revised.join(','));
	await page.screenshot({ path: `${outDir}/2-sidebar.png`, clip: { x: 0, y: 0, width: 330, height: 950 } });
	page.once('dialog', (d) => d.accept());
	await page.locator('.sb-round-reset').click();
	check('New round clears ticks', !(await page.locator('#starlight__sidebar input.sb-check:visible').first().isChecked()));
}

// Section screenshots.
for (const [sel, name] of [
	['.checkpoint', '3-checkpoint'],
	['.callout-insight', '4-insight'],
	['.refresher', '5-refresher'],
]) {
	const el = page.locator(sel).first();
	if (await el.count()) {
		await el.scrollIntoViewIfNeeded();
		await page.waitForTimeout(300);
		await el.screenshot({ path: `${outDir}/${name}.png` });
	}
}
const card = page.locator('.recall-card');
await card.scrollIntoViewIfNeeded();
await card.locator('details').nth(0).evaluate((d) => (d.open = true));
await card.locator('details').nth(1).evaluate((d) => (d.open = true));
await page.waitForTimeout(300);
await card.screenshot({ path: `${outDir}/6-test-yourself.png` });

// Quick revise.
await page.evaluate(() => window.scrollTo(0, 0));
await page.locator('#fn-qr-switch').click();
await page.waitForTimeout(300);
const visible = await page.evaluate(() =>
	[...document.querySelectorAll('.sl-markdown-content > *')]
		.filter((e) => getComputedStyle(e).display !== 'none')
		.map((e) => e.className || e.tagName)
		.slice(0, 40),
);
check('quick revise hides body paragraphs', !(await page.locator('.sl-markdown-content > p').first().isVisible()));
check('quick revise keeps checkpoints + test yourself', (await page.locator('.checkpoint').first().isVisible()) && (await card.isVisible()));
await page.screenshot({ path: `${outDir}/7-quick.png` });
await page.locator('#fn-qr-switch').click();

console.log(results.join('\n'));
console.log('visible in quick revise:', [...new Set(visible)].join(' | '));
console.log(errors.length ? errors.join('\n') : 'no console errors');
await browser.close();
