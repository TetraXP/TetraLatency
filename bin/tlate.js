#!/usr/bin/env node
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const script = fileURLToPath(new URL('../tlate.py', import.meta.url));
const override = process.env.TLATE_PYTHON;
const candidates = override
    ? [[override]]
    : process.platform === 'win32'
        ? [['python'], ['py', '-3'], ['python3']]
        : [['python3'], ['python']];

function launch(args) {
    for (const [python, ...prefix] of candidates) {
        const check = spawnSync(python, [...prefix, '-c', 'import sys; sys.exit(sys.version_info < (3, 10))'], {
            stdio: 'ignore', timeout: 5000, windowsHide: true,
        });
        if (check.status !== 0) continue;

        const result = spawnSync(python, [...prefix, script, ...args], { stdio: 'inherit' });
        if (!result.error) return result.status ?? (result.signal === 'SIGINT' ? 130 : 1);
        if (['ENOENT', 'EACCES'].includes(result.error.code)) continue;
        console.error('tlate: could not start Python:', result.error.code);
        return 1;
    }
    console.error(override
        ? 'tlate: TLATE_PYTHON must point to a working Python 3.10+ executable.'
        : 'tlate: install Python 3.10+ or set TLATE_PYTHON to its executable.');
    return 1;
}

process.exitCode = launch(process.argv.slice(2));
