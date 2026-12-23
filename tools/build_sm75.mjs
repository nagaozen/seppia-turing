import { spawnSync } from 'node:child_process';
import { closeSync, existsSync, mkdirSync, openSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('../', import.meta.url));
const dir = join(root, 'build', 'sm75');
mkdirSync(dir, { recursive: true });
const summary = join(dir, 'summary.txt');
writeFileSync(summary, '');

function report(line) {
    console.log(line);
    writeFileSync(summary, line + '\n', { flag: 'a' });
}

function run(stage, command, args) {
    const log = join(dir, stage + '.log');
    report('Running ' + command + ' ' + args.join(' '));
    console.log('Log: ' + log);
    const fd = openSync(log, 'w');
    let result;
    try {
        result = spawnSync(command, args, { cwd: root, stdio: ['ignore', fd, fd] });
    } finally {
        closeSync(fd);
    }
    if (result.error) {
        report(result.error.message);
        process.exit(1);
    }
    const lines = readFileSync(log, 'utf8').split(/\r?\n/).filter(Boolean);
    if (result.status !== 0) {
        report(stage + ' failed, exit ' + (result.status ?? result.signal));
        let count = 0;
        const seen = new Set();
        for (const line of lines) {
            if (/^FAILED:/.test(line)) {
                count = 0;
                seen.clear();
                report(line.slice(0, 400));
            } else if (/(?:\berror\b|\bfatal\b|unresolved external|undefined reference|ninja:)/i.test(line)) {
                const key = line.replace(/^ptxas .+?\.ptx, line \d+;\s*/i, '');
                if (seen.has(key) || count >= 5) continue;
                seen.add(key);
                count++;
                report(key.slice(0, 500));
            }
        }
        if (stage !== 'build' || count === 0) report(lines.slice(-10).map(x => x.slice(0, 400)).join('\n'));
        process.exit(result.status || 1);
    }
    report('PASS ' + stage);
    if (stage === 'doctor') report(lines.join('\n'));
}

const extra = [];
if (process.platform === 'win32' && process.env.VSINSTALLDIR) {
    const bundled = join(process.env.VSINSTALLDIR, 'Common7', 'IDE', 'CommonExtensions',
                         'Microsoft', 'CMake', 'Ninja', 'ninja.exe');
    if (existsSync(bundled) && !existsSync(join(dir, 'CMakeCache.txt')) &&
        spawnSync('ninja', ['--version'], { cwd: root }).status !== 0) {
        extra.push('-DCMAKE_MAKE_PROGRAM=' + bundled);
    }
}
run('configure', 'cmake', ['--preset', 'sm75', ...extra]);
run('build', 'cmake', ['--build', '--preset', 'sm75', '--parallel', '4', '--', '-k', '0']);
run('doctor', join(dir, process.platform === 'win32' ? 'seppia.exe' : 'seppia'), ['doctor']);
