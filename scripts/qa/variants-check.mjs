// Usage: node scripts/qa/variants-check.mjs <outDir>
// Interaction checks for the LoRA-family comparison and Q&A pages.
import { chromium } from 'playwright';
import fs from 'node:fs';
const [outDir] = process.argv.slice(2);
const BASE = process.env.QA_BASE ?? 'http://localhost:4321';
const local = process.env.LOCALAPPDATA + '/ms-playwright/chromium-1243/chrome-win64/chrome.exe';
const browser = await chromium.launch(fs.existsSync(local) ? { executablePath: local } : {});
const page = await (await browser.newContext({ viewport: { width: 1400, height: 950 } })).newPage();
const errors = [];
page.on('pageerror', (e) => errors.push('pageerror ' + e.message));
page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
const out = [];
const check = (n, ok, x = '') => out.push(`${ok ? 'PASS' : 'FAIL'}  ${n}${x ? '  (' + x + ')' : ''}`);

// Comparison page
await page.goto(BASE + '/fine-tuning/peft/choosing-lora-variant/', { waitUntil: 'networkidle' });
const sb = await page.evaluate(() => {
	const links = [...document.querySelectorAll('#starlight__sidebar a')].map((a) => a.textContent.trim());
	return { boxes: document.querySelectorAll('#starlight__sidebar input.sb-check').length, ia3: links.some((t) => /IA³|IA3/.test(t)), round: document.querySelector('.sb-round')?.textContent ?? '' };
});
check('sidebar has 26 tick boxes (11 PEFT + 3 foundations + 4 sft + 2 data + 4 failure-modes + 2 alignment)', sb.boxes === 26,`${sb.boxes}; ${sb.round.trim()}`);
check('no IA³ in sidebar', !sb.ia3);

// Decision tree: walk every path. Drills: every option shows feedback, one best per stage.
async function checkTree(label, expected, shot) {
	const tree = page.locator('.dtree');
	const seen = new Set();
	async function walk() {
		const result = tree.locator('.dt-result-title');
		if (await result.count()) {
			seen.add(await result.textContent());
			return;
		}
		const n = await tree.locator('.dt-options button').count();
		for (let i = 0; i < n; i++) {
			await tree.locator('.dt-options button').nth(i).click();
			await walk();
			await tree.getByRole('button', { name: '← Back one step' }).click();
		}
	}
	await tree.scrollIntoViewIfNeeded();
	await walk();
	check(`${label}: decision tree reaches all ${expected} results`, seen.size === expected, [...seen].join(', '));
	if (shot) await tree.screenshot({ path: `${outDir}/${shot}` });
}
async function checkDrills(label, shot) {
	const drill = page.locator('.sdrill');
	await drill.scrollIntoViewIfNeeded();
	const nDrills = await drill.locator('.sd-tab').count();
	let stages = 0;
	let ok = true;
	for (let d = 0; d < nDrills; d++) {
		await drill.locator('.sd-tab').nth(d).click();
		for (;;) {
			const opts = drill.locator('.sd-opt');
			const n = await opts.count();
			let best = 0;
			for (let i = 0; i < n; i++) {
				await opts.nth(i).click();
				if (!(await drill.locator('.sd-feedback').isVisible())) ok = false;
				if (await opts.nth(i).evaluate((e) => e.classList.contains('sd-best'))) best++;
			}
			if (best !== 1) ok = false;
			stages++;
			const twist = drill.getByRole('button', { name: 'Now the problem changes →' });
			if (await twist.count()) await twist.click();
			else break;
		}
	}
	check(`${label}: every drill stage gives feedback and has exactly one best option`, ok && nDrills > 0, `${nDrills} drills, ${stages} stages`);
	if (shot) {
		await drill.locator('.sd-tab').nth(0).click();
		await drill.locator('.sd-opt').nth(0).click();
		await drill.screenshot({ path: `${outDir}/${shot}` });
	}
}

await checkTree('LoRA variants', 6, 'tree.png');
await checkDrills('LoRA variants', 'drill.png');

// Fine-tuning foundations pages.
for (const [slug, results] of [['sft-vs-preference-and-rl', 6], ['when-to-fine-tune', 6]]) {
	await page.goto(`${BASE}/fine-tuning/foundations/${slug}/`, { waitUntil: 'networkidle' });
	await checkTree(slug, results, `${slug}-tree.png`);
	await checkDrills(slug, `${slug}-drill.png`);
}

// SFT: diagnosis tree on the exposure-bias and repetition page.
await page.goto(`${BASE}/post-training/failure-modes/exposure-bias-and-repetition/`, { waitUntil: 'networkidle' });
await checkTree('exposure-bias-and-repetition', 6, 'exposure-bias-and-repetition-tree.png');

await page.goto(`${BASE}/fine-tuning/sft/continued-pretraining/`, { waitUntil: 'networkidle' });
await checkTree('continued-pretraining', 7, 'continued-pretraining-tree.png');

await page.goto(`${BASE}/fine-tuning/sft/knowledge-distillation/`, { waitUntil: 'networkidle' });
await checkTree('knowledge-distillation', 5, 'knowledge-distillation-tree.png');

// Q&A hub
await page.goto(BASE + '/fine-tuning/peft/lora-family-qna/', { waitUntil: 'networkidle' });
const hub = page.locator('.qna-hub');
const count = async () => Number((await hub.locator('.pr-hint').textContent()).match(/^(\d+)/)[1]);
const total = await count();
check('hub loads questions from all pages', total > 100, `${total} questions`);
const chips = await hub.locator('.qh-row').first().locator('button').allTextContents();
check('hub lists 9 pages', chips.length === 9, chips.join(' | '));
await hub.locator('select').first().selectOption('calculate');
const calc = await count();
check('type filter narrows', calc > 0 && calc < total, `${calc} calculate`);
await hub.locator('select').first().selectOption('');
await hub.locator('.qh-row').first().locator('button').nth(0).click();
const noLora = await count();
check('page toggle removes that page', noLora < total, `${noLora} without LoRA`);
await hub.locator('.qh-row').first().locator('button').nth(0).click();
await hub.getByRole('button', { name: 'Mixed' }).click();
const srcs = new Set();
for (let i = 0; i < 12; i++) {
	srcs.add(await hub.locator('.pr-chip-src').textContent());
	await hub.getByRole('button', { name: 'Next →' }).click();
}
check('mixed mode draws from several pages', srcs.size >= 4, [...srcs].join(', '));
await hub.getByRole('button', { name: /Reveal/ }).click();
await hub.getByRole('button', { name: 'Shaky' }).click();
const next = await hub.locator('.pr-next').textContent();
check('rating updates next review', /3 days/.test(next), next);
const srsKeys = await page.evaluate(() => Object.keys(JSON.parse(localStorage.getItem('fn:srs:v1') || '{}')).length);
check('rating stored in spaced-repetition store', srsKeys > 0, `${srsKeys} item(s)`);
check('no duplicate Practice block on hub page', (await page.locator('#practice').count()) === 0);
await hub.screenshot({ path: `${outDir}/hub.png` });

// Old early-method URLs redirect to the merged page.
for (const old of ['adapter-tuning', 'prompt-tuning', 'prefix-tuning']) {
	await page.goto(`${BASE}/fine-tuning/peft/${old}/`, { waitUntil: 'networkidle' });
	check(`/${old}/ redirects to merged page`, page.url().includes('/adapters-prompt-prefix-tuning/'), page.url());
}

// Old fine-tuning URLs redirect to their replacements.
for (const [old, target] of [
	['foundations/fine-tuning-decision-framework', '/fine-tuning/foundations/when-to-fine-tune/'],
	['foundations/rag-vs-fine-tuning', '/fine-tuning/foundations/when-to-fine-tune/'],
	['foundations/capability-gap-diagnosis', '/fine-tuning/foundations/when-to-fine-tune/'],
	['foundations/full-fine-tuning', '/fine-tuning/peft/peft-overview/'],
	['objectives/instruction-tuning', '/fine-tuning/sft/instruction-tuning/'],
	['objectives/domain-adaptation', '/fine-tuning/sft/continued-pretraining/'],
	['objectives/knowledge-distillation', '/fine-tuning/sft/knowledge-distillation/'],
	['objectives/chat-templates', '/fine-tuning/sft/sft-mechanics/'],
]) {
	await page.goto(`${BASE}/fine-tuning/${old}/`, { waitUntil: 'networkidle' });
	check(`/fine-tuning/${old}/ redirects`, page.url().includes(target), page.url());
}

// Exposure bias moved from pretraining into the SFT concept page.
await page.goto(`${BASE}/pretraining/objectives/exposure-bias/`, { waitUntil: 'networkidle' });
check('/pretraining/objectives/exposure-bias/ redirects', page.url().includes('/post-training/failure-modes/exposure-bias-and-repetition/'), page.url());

console.log(out.join('\n'));
console.log(errors.length ? errors.join('\n') : 'no console errors');
await browser.close();
