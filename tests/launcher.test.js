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

test('invalid numeric options identify the argument and preserve exit code 2', () => {
    for (const [flag, value] of [['--workers', '0'], ['--limit', '101'], ['--timeout', 'nan']]) {
        const result = run(flag, value);
        assert.equal(result.status, 2, result.stderr);
        assert.ok(result.stderr.includes(`error: ${flag} must be`), result.stderr);
    }
});

test('an invalid interpreter override fails without falling back to PATH', () => {
    const result = spawnSync(process.execPath, [bin, '--demo', '--json'], {
        encoding: 'utf8',
        env: { ...process.env, TLATE_PYTHON: fileURLToPath(new URL('./missing-python', import.meta.url)) },
    });
    assert.equal(result.status, 1, result.stderr);
    assert.match(result.stderr, /TLATE_PYTHON/);
    assert.equal(result.stdout, '');
});

test('package and CLI version agree', async () => {
    const { readFileSync } = await import('node:fs');
    const pkg = JSON.parse(readFileSync(new URL('../package.json', import.meta.url)));
    assert.equal(run('--version').stdout.trim(), 'TetraLatency ' + pkg.version);
});
