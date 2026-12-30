#!/usr/bin/env node
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const script = fileURLToPath(new URL('../tlate.py', import.meta.url));
const candidates = process.env.TLATE_PYTHON
    ? [[process.env.TLATE_PYTHON]]
    : process.platform === 'win32'
        ? [['python'], ['py', '-3'], ['python3']]
        : [['python3'], ['python']];

let launched = false;
for (const [python, ...prefix] of candidates) {
    const check = spawnSync(python, [...prefix, '-c', 'import sys; sys.exit(sys.version_info < (3, 10))'], {
        stdio: 'ignore', timeout: 5000, windowsHide: true,
    });
    if (check.status !== 0) continue;
    const result = spawnSync(python, [...prefix, script, ...process.argv.slice(2)], {
        stdio: 'inherit', shell: false,
    });
    if (result.error) {
        if (['ENOENT', 'EACCES'].includes(result.error.code)) continue;
        console.error('tlate: could not start Python:', result.error.code);
        process.exitCode = 1;
        launched = true;
        break;
    }
    launched = true;
    process.exitCode = result.status ?? (result.signal === 'SIGINT' ? 130 : 1);
    break;
}
if (!launched) {
    console.error('tlate: install Python 3.10+ or set TLATE_PYTHON to its executable.');
    process.exitCode = 1;
}
