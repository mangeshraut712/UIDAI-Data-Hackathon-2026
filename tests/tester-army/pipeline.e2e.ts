import { test, expect } from 'e2e';
import { execFileSync } from 'node:child_process';
function run(mode: string) {
  return JSON.parse(execFileSync(process.env.PYTHON ?? 'python3', ['tests/tester-army/pipeline.py', mode], { encoding: 'utf8', timeout: 330000 }));
}
test('real analysis CLI combines chunks and generates report graphics and dashboard', async () => {
 const r = run('pipeline');
 expect(r.code).toBe(0);
 expect(r.rows).toEqual({ enrolment: 1440, demographic: 1440, biometric: 1440 });
 expect(r.states).toEqual({ enrolment: 12, demographic: 12, biometric: 12 });
 expect(r.totals_valid).toBe(true);
 expect(r.plots).toBe(1);
 expect(r.plot_bytes).toBeGreaterThan(1000);
 expect(r.dashboard).toBe(true);
 expect(r.summary).toBe(true);
});
test('CLI rejects a nonexistent data workspace', async () => {
 const r = run('invalid'); expect(r.code).toBe(2); expect(r.valid_error).toBe(true);
});
test('CLI propagates missing input failure without processed outputs', async () => {
 const r = run('empty'); expect(r.code).toBe(1); expect(r.failed).toBe(true); expect(r.outputs).toEqual([]);
});

test('missing pipeline modules cannot falsely report success', async () => {
 const r = run('missing-module'); expect(r.code).toBe(1); expect(r.summary).toBe(true);
});

test('all seven analysis and visualization modules run with synthetic aggregates', { timeout: 360000 }, async () => {
 const r = run('full'); expect(r.code).toBe(0); expect(r.summary).toBe(true); expect(r.charts).toBe(13); expect(r.charts_valid).toBe(true); expect(r.advanced_complete).toBe(true); expect(r.iit_complete).toBe(true); expect(r.totals_valid).toBe(true); expect(r.dashboard).toBe(true);
});

test('module timeout fails the pipeline and reaps the owned child', async () => {
 const r = run('timeout'); expect(r.code).toBe(1); expect(r.timeout).toBe(true); expect(r.alive).toBe(false); expect(r.late_output).toBe(false);
});

test('generated dashboard renders and monthly slider and legend respond in Chromium', async () => {
 const r = run('browser'); expect(r.charts).toBe(8); expect(r.slider).toBe(true); expect(r.legend).toBe(true); expect(r.errors).toBe(0);
});
