import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

const bin = fileURLToPath(new URL('../bin/tlate.js', import.meta.url));
const run = (...args) => spawnSync(process.execPath, [bin, ...args], { encoding: 'utf8' });

test('launcher forwards options and returns machine-readable output', () => {
    const result = run('--demo', '--json');
    assert.equal(result.status, 0, result.stderr);
    const { mode, results } = JSON.parse(result.stdout);
    assert.equal(mode, 'demo');
    assert.equal(results.length, 6);
    assert.equal(results.at(-1).status, 'timeout');
});

test('invalid option preserves exit code', () => {
    const result = run('--workers', '0');
    assert.equal(result.status, 2, result.stderr);
});

test('package and CLI version agree', async () => {
    const { readFileSync } = await import('node:fs');
    const pkg = JSON.parse(readFileSync(new URL('../package.json', import.meta.url)));
    assert.equal(run('--version').stdout.trim(), 'TetraLatency ' + pkg.version);
});
