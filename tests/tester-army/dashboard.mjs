import { chromium, expect } from 'playwright/test';
import { readFile } from 'node:fs/promises';
const browser = await chromium.launch({ headless: true });
try {
 const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
 let stage = 'initial';
 const errors = []; page.on('pageerror', e => errors.push(stage + ': ' + e.message + ' ' + e.stack));
 // Render the actual export without substituting a different Plotly build.
 await page.route('**/*', route => route.abort());
 await page.setContent(await readFile(process.argv[2], 'utf8'));
 await expect(page.locator('.plotly-graph-div .main-svg').first()).toBeVisible();
 await expect(page.locator('.plotly-graph-div')).toHaveCount(8);
 await expect(page.locator('#chart5 .slider-label').first()).toBeVisible();
 const expected = JSON.parse(process.argv[3]);
 const ratios = await page.locator('#chart6').evaluate(el =>
   Object.fromEntries(el.calcdata[0].map((point, i) => [el.data[0].y[i], point.x]))
 );
 expect(Object.keys(ratios).sort()).toEqual(Object.keys(expected).sort());
 for (const [state, value] of Object.entries(expected)) expect(ratios[state]).toBeCloseTo(value, 7);
 const shares = await page.locator('#chart7').evaluate(el =>
   el.calcdata[0].map((_, i) => el.calcdata.reduce((sum, trace) => sum + trace[i].s, 0))
 );
 expect(shares).toHaveLength(6);
 for (const total of shares) expect(total).toBeCloseTo(100, 5);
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
 stage = 'mobile chart scrolling';
 await page.setViewportSize({width: 320, height: 680});
 await expect(page.locator('.card')).toHaveCount(8);
 for (const card of await page.locator('.card').all()) {
   const result = await card.evaluate(container => {
     const caption = container.querySelector('p');
     const before = caption.getBoundingClientRect().left;
     const pane = container.querySelector('.chart-scroll') || container;
     pane.scrollLeft = pane.scrollWidth;
     return { moved: pane.scrollLeft > 0, captionShift: caption.getBoundingClientRect().left - before };
   });
   expect(result).toEqual({ moved: true, captionShift: 0 });
 }
 const firstChart = page.getByRole('region', {name: 'Daily enrolments', exact: true});
 await firstChart.focus();
 await page.keyboard.press('ArrowLeft');
 await expect.poll(() => firstChart.evaluate(el => el.scrollLeft + el.clientWidth < el.scrollWidth - 1)).toBe(true);
 if (errors.length) throw new Error(errors.join('; '));
 console.log(JSON.stringify({ charts: 8, slider: true, legend: true, errors: 0 }));
} finally { await browser.close(); }
