import type { E2EConfig } from 'e2e';
export default { tests: 'tests/tester-army/**/*.e2e.ts', targets: [{ name: 'cli', platform: 'cli' }], workers: 1, retries: 0, timeout: 180000, trace: 'off' } satisfies E2EConfig;
