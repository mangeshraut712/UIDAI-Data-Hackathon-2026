import { chromium, expect } from 'playwright/test';
import { readFile } from 'node:fs/promises';
const browser = await chromium.launch({ headless: true });
try {
 const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
 let stage = 'initial';
 const errors = []; page.on('pageerror', e => errors.push(stage + ': ' + e.message + ' ' + e.stack));
 await page.route('**/*', async route => {
   if (route.request().url().includes('cdn.plot.ly')) await route.fulfill({ contentType: 'text/javascript', body: await readFile(process.argv[3], 'utf8') });
   else await route.abort();
 });
 await page.setContent(await readFile(process.argv[2], 'utf8'));
 await expect(page.locator('.plotly-graph-div .main-svg').first()).toBeVisible();
 await expect(page.locator('.plotly-graph-div')).toHaveCount(8);
 await expect(page.locator('#chart5 .slider-label').first()).toBeVisible();
 // Select a real rendered monthly slider control; verify the plotted month changed.
 stage = 'slider';
 const before = await page.locator('#chart5').evaluate(el => el._fullLayout.sliders[0].active);
 const rail = page.locator('#chart5 .slider-rail-touch-rect');
 const box = await rail.boundingBox();
 await rail.click({ position: { x: box.width - 15, y: box.height / 2 } });
 await expect.poll(() => page.locator('#chart5').evaluate(el => el._fullLayout.sliders[0].active)).toBeGreaterThan(before);
 stage = 'legend';
 await page.locator('#chart1 .legendtoggle').first().click();
 await expect.poll(() => page.locator('#chart1').evaluate(el => el.data[0].visible)).toBe('legendonly');
 if (errors.length) throw new Error(errors.join('; '));
 console.log(JSON.stringify({ charts: 8, slider: true, legend: true, errors: 0 }));
} finally { await browser.close(); }
