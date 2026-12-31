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

function run(stage, command, args, cwd = root, env = process.env) {
    const log = join(dir, stage + '.log');
    report('Running ' + command + ' ' + args.join(' '));
    console.log('Log: ' + log);
    const fd = openSync(log, 'w');
    let result;
    try {
        result = spawnSync(command, args, { cwd, env, stdio: ['ignore', fd, fd] });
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
    if (stage === 'doctor' || stage === 'kquant' || stage === 'spill' || stage === 'spill-q8k') report(lines.join('\n'));
}

function ensureMsvc() {
    // A cached CMake configure can succeed even when NVCC cannot find cl.exe.
    const env = process.env;
    if (env.INCLUDE && env.LIB && env.VSCMD_ARG_TGT_ARCH?.toLowerCase() !== 'x86' &&
        spawnSync('cl.exe', ['/?'], { stdio: 'ignore' }).status === 0) return;

    if (env.SEPPIA_VS_BOOTSTRAP) {
        report('VS setup did not provide cl.exe, INCLUDE and LIB. Check the VS 2022 C++ workload and Windows SDK.');
        process.exit(1);
    }
    const locator = join(env['ProgramFiles(x86)'] || 'C:\\Program Files (x86)',
                         'Microsoft Visual Studio', 'Installer', 'vswhere.exe');
    const vs = spawnSync(locator, ['-latest', '-products', '*', '-version', '[17.0,18.0)',
        '-requires', 'Microsoft.VisualStudio.Component.VC.Tools.x86.x64',
        '-property', 'installationPath', '-utf8'], { encoding: 'utf8' });
    const install = vs.stdout?.trim();
    const setup = install && join(install, 'Common7', 'Tools', 'VsDevCmd.bat');
    if (vs.status !== 0 || !setup || !existsSync(setup)) {
        report('Cannot locate VS 2022 x64 C++ tools. Retry in an x64 VS Developer PowerShell or check the C++ workload.');
        process.exit(1);
    }

    // Run Node inside the initialized shell. Keep the parent environment unchanged.
    report('Loading VS 2022 x64 tools from ' + install);
    const command = 'call "%SEPPIA_VS_BOOTSTRAP%" -no_logo -arch=x64 -host_arch=x64' +
                    ' && "%SEPPIA_NODE%" "%SEPPIA_BUILD_SCRIPT%"' +
                    process.argv.slice(2).filter(a => ['--check-kquant', '--check-spill', '--check-memory'].includes(a))
                        .map(a => ' ' + a).join('');
    const child = spawnSync(env.ComSpec || 'cmd.exe', ['/d', '/v:off', '/s', '/c', command], {
        cwd: root, stdio: 'inherit', windowsVerbatimArguments: true,
        env: { ...env, SEPPIA_VS_BOOTSTRAP: setup, SEPPIA_NODE: process.execPath,
               SEPPIA_BUILD_SCRIPT: fileURLToPath(import.meta.url) }
    });
    if (child.error) report(child.error.message);
    process.exit(child.status ?? 1);
}

if (process.platform === 'win32') {
    ensureMsvc();
    const source = join(dir, 'toolchain.cu');
    writeFileSync(source, '#include <cstddef>\n#include <cstdint>\n#include <span>\n' +
                          'static_assert(sizeof(void*) == 8);\nint main() { return 0; }\n');
    run('toolchain', 'nvcc', ['-std=c++20', '-arch=sm_75', source, '-o', join(dir, 'toolchain.exe')], dir);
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
run('configure', 'cmake', ['--preset', 'sm75', '-DSEPPIA_BUILD_TESTS=ON', ...extra]);
run('build', 'cmake', ['--build', '--preset', 'sm75', '--parallel', '1', '--', '-k', '0']);
run('doctor', join(dir, process.platform === 'win32' ? 'seppia.exe' : 'seppia'), ['doctor']);
if (process.argv.includes('--check-kquant')) {
    run('kquant-build', 'cmake', ['--build', dir, '--target', 'test_kernels_sm75_kquant', '--parallel', '1']);
    run('kquant', join(dir, process.platform === 'win32' ? 'test_kernels_sm75_kquant.exe' : 'test_kernels_sm75_kquant'), []);
}

if (process.argv.includes('--check-spill')) {
    run('spill-build', 'cmake', ['--build', dir, '--target', 'test_sm75_spill', 'test_spill_moe_host', '--parallel', '1']);
    run('spill-host', join(dir, process.platform === 'win32' ? 'test_spill_moe_host.exe' : 'test_spill_moe_host'), []);
    const test = join(dir, process.platform === 'win32' ? 'test_sm75_spill.exe' : 'test_sm75_spill');
    run('spill', test, [], root, { ...process.env, SEPPIA_SM75_Q8_K: '0' });
    run('spill-q8k', test, [], root, { ...process.env, SEPPIA_SM75_Q8_K: '1' });
}

if (process.argv.includes('--check-memory')) {
    const names = ['gpu_memory_plan', 'models_qwen4_ple', 'vmm_elastic_kv',
                   'vmm_elastic_roundtrip', 'kernels_qwen4_ple'];
    run('memory-build', 'cmake', ['--build', dir, '--parallel', '1', '--target',
                                  ...names.map(name => 'test_' + name)]);
    for (const name of names) {
        const suffix = process.platform === 'win32' ? '.exe' : '';
        run(name, join(dir, 'test_' + name + suffix), [], dir);
    }
}
