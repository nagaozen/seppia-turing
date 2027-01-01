// First inference check on a local checkpoint. Benchmark mode starts a temporary loopback server.
import { dell, dellProfile } from './dell_sm75.mjs';
import { spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const dir = fileURLToPath(new URL('../build/sm75/', import.meta.url));
const exe = join(dir, process.platform === 'win32' ? 'seppia.exe' : 'seppia');
const [model, mode, ...extra] = process.argv.slice(2);
const chunk = /^--chunk-(128|256|1)$/.exec(mode)?.[1];
const replay = mode === '--replay-bf16' || mode === '--replay-int8';
const childRun = replay || Boolean(chunk);
function fail(message) {
    console.error(message);
    process.exit(1);
}
if (!model || (mode && !childRun && !['--serve', '--serve-fp32', '--plan-only', '--bench-spill', '--bench-split', '--bench-q8k', '--bench-residency', '--serve-larger', '--serve-retain', '--bench-overlap', '--serve-overlap', '--serve-split', '--serve-hybrid', '--bench', '--bench-256', '--bench-no-cache', '--bench-native', '--serve-no-cache', '--bench-bf16', '--diagnose', '--isolate', '--boundary'].includes(mode)) || extra.length !== (childRun ? 1 : 0)) {
    fail('Usage: node tools/qwen4_sm75.mjs MODEL [--serve|--serve-fp32|--plan-only|--bench-spill|--bench-split|--bench-q8k|--bench-residency|--serve-larger|--serve-retain|--bench-overlap|--serve-overlap|--serve-split|--serve-hybrid|--bench|--bench-256|--bench-no-cache|--bench-native|--serve-no-cache|--bench-bf16|--diagnose|--isolate|--boundary]');
}
const path = resolve(model.trim().replace(/^"(.*)"$/, '$1'));
if (!existsSync(exe)) fail('Build the CLI first with node tools/build_sm75.mjs');
if (!model.trim() || !existsSync(path)) fail('Checkpoint not found: ' + path);
if (/\.basalt$/i.test(path)) fail('Use the original GGUF or Safetensors directory.');
mkdirSync(dir, { recursive: true });
if (mode === '--bench-native') {
    if (process.env.SEPPIA_SM75_MOE_BF16 === '1') fail('Unset SEPPIA_SM75_MOE_BF16 first.');
    console.log('Auditing the no-cache copy-v2 benchmark. Output follows after server shutdown.');
    const child = spawnSync(process.execPath, [fileURLToPath(import.meta.url), path, '--bench-no-cache'],
        { encoding: 'utf8', maxBuffer: 16 * 1024 * 1024,
          env: { ...process.env, SEPPIA_SM75_AUDIT_MOE: '1' } });
    if (child.error) fail(child.error.message);
    const log = child.stdout + '\n' + child.stderr;
    const records = [...log.matchAll(/\[sm75-moe\] (gate_up|down) (q5_k|q6_k|q8_0) (\d+)/g)];
    console.log(log.replace(/\[sm75-moe\] (gate_up|down) (q5_k|q6_k|q8_0) \d+\r?\n/g, '').trim());
    if (child.status !== 0) fail('Benchmark failed. Inspect the run directory above.');
    // Exclude the 47-token warmup. Each measured prompt fits one 256-token chunk.
    const measured = records.filter(r => r[3] === '228');
    for (const side of ['gate_up', 'down']) {
        const rows = measured.filter(r => r[1] === side);
        const q5 = rows.filter(r => r[2] === 'q5_k').length;
        const q6 = rows.filter(r => r[2] === 'q6_k').length;
        console.log(side, 'Q5_K', q5, 'Q6_K', q6, 'Q8_0', rows.length - q5 - q6);
    }
    if (log.includes('moe_prefill_bf16_fallback')) fail('BF16 MoE prefill fallback detected.');
    const mixed = Number(/transcoded (\d+) mixed gate\/up MoE/.exec(log)?.[1] ?? 0);
    if (measured.length !== 240) fail('Expected 240 native projections. Check model and build.');
    for (let i = 0; i < 3; ++i) {
        const pass = measured.slice(i * 80, (i + 1) * 80);
        if (pass.filter(r => r[1] === 'gate_up').length !== 40)
            fail('Expected 40 gate/up and 40 down projections per pass.');
        const packed = pass.filter(r => r[1] === 'gate_up' && r[2] === 'q8_0').length;
        if (packed < mixed) fail('Missing native Q8_0 coverage for mixed gate/up layers.');
    }
    if (!['q5_k', 'q6_k'].every(fmt => measured.some(r => r[2] === fmt)))
        fail('Expected the mixed Q5_K/Q6_K checkpoint.');
    console.log('PASS 240 native SM75 projections across three measured requests.');
    process.exit(0);
}
const out = childRun ? join(extra[0], chunk || mode.slice(9)) : mkdtempSync(join(dir, 'qwen4-'));
if (childRun) mkdirSync(out);
console.log('Run directory:', out);
if (mode === '--bench-q8k' || mode === '--bench-spill' || mode === '--bench-split' || mode === '--bench-overlap' || mode === '--bench-residency') {
    const { compare } = await import('./bench_spill.mjs');
    compare(fileURLToPath(import.meta.url), path, out, mode);
    process.exit(0);
}
if (mode === '--diagnose' || mode === '--isolate') {
    const isolate = mode === '--isolate';
    const results = {};
    for (const variant of isolate ? ['128', '256', '1'] : ['bf16', 'int8']) {
        console.log('Fresh server test:', isolate ? 'INT8 KV, prefill chunk' : 'KV', variant);
        const child = spawnSync(process.execPath, [fileURLToPath(import.meta.url), path,
            (isolate ? '--chunk-' : '--replay-') + variant, out], { stdio: 'inherit' });
        const summary = join(out, variant, 'summary.json');
        results[variant] = existsSync(summary) ? JSON.parse(readFileSync(summary, 'utf8')) :
            { passed: false, error: child.error?.message || 'Incomplete run, exit ' + child.status };
    }
    writeFileSync(join(out, 'diagnosis.json'), JSON.stringify(results, null, 2));
    console.log(isolate ? 'Isolation:' : 'Diagnosis:', JSON.stringify(results));
    process.exit(Object.values(results).every(r => r.passed) ? 0 : 2);
}
const profile = dellProfile(mode, process.env);
if (profile) {
    Object.assign(process.env, profile);
    console.log('Dell retain', profile.SEPPIA_SM75_Q8_K === '1' ? 'Q8_K' : 'FP32',
                profile.SEPPIA_SM75_WORKERS, 'requested workers, reserve', dell.reserve, 'MiB');
}
const larger = mode === '--serve-larger' ||
    (mode === '--bench-no-cache' && process.env.SEPPIA_SM75_BENCH_LARGER === '1');
const split = (larger && mode !== '--bench-no-cache') || mode === '--serve-split' || mode === '--serve-overlap';
const serve = mode?.startsWith('--serve');
if (serve && !profile) {
    process.env.SEPPIA_SM75_RETAIN_CACHE = '0';
    process.env.SEPPIA_SM75_OVERLAP = mode === '--serve-overlap' ? '1' : '0';
    process.env.SEPPIA_SM75_GPU_PREFILL = split ? '1' : '0';
}
const noCache = !!profile || mode === '--bench-no-cache' || serve;
const spill = profile || split || mode === '--serve-hybrid' ? 'hybrid' :
    mode === '--bench-no-cache' ? (process.env.SEPPIA_SM75_BENCH_SPILL ?? 'gpu') : 'auto';
const flags = [path, '--ctx', '2048', '--prefill-chunk', chunk || (mode === '--bench-256' || noCache ? '256' : '128'), '--max-batch', '1',
    '--vram-budget', 'auto', '--moe-host-budget', 'auto', '--spill-mode', spill,
    '--embed-host', 'on', '--quant', mode?.endsWith('-bf16') ? 'kv=bf16' : 'kv=int8', '--kv-host-budget', 'off',
    '--kv-disk', 'off', '--drafter', 'none', '--no-vision', '--no-cuda-graphs'];
const paired = mode === '--bench-no-cache' && process.env.SEPPIA_SM75_BENCH_MMAP === '1';
if (paired || profile) flags.push('--ple-io', 'mmap', '--kv-grow', 'on');
if (profile || paired) flags.push('--vram-reserve',
    (paired && process.env.SEPPIA_SM75_TRIAL_RESERVE) || dell.reserve + 'M');
else if (larger) flags.push('--vram-reserve', '384M');
if (noCache) flags.push('--cache-isolation', 'off');
writeFileSync(join(out, 'flags.json'), JSON.stringify(flags, null, 2));

function run(stage, args) {
    console.log('Running seppia ' + stage);
    const result = spawnSync(exe, [stage, ...flags, ...args], {
        encoding: 'utf8', maxBuffer: 32 * 1024 * 1024
    });
    const stdout = result.stdout || '';
    const stderr = result.stderr || '';
    writeFileSync(join(out, stage + '.log'), stdout + '\n' + stderr);
    if (result.error) fail(result.error.message);
    return { stdout, stderr, status: result.status ?? result.signal };
}

const plan = run('plan', ['--json']);
let memory;
try {
    memory = JSON.parse(plan.stdout);
} catch {
    fail('No JSON plan. ' + (plan.stderr || plan.stdout).slice(-2000));
}
writeFileSync(join(out, 'plan.json'), plan.stdout);
if (plan.status !== 0 || memory?.is_feasible !== true) {
    fail('Stopped before loading weights. ' + (memory?.reject_reason || plan.stderr || plan.status));
}
if ((paired || profile) && (memory.fitted_ctx_tokens !== 2048 || memory.kv_reserved_pages !== 128))
    fail('Expected 128 reserved KV pages for 2048 tokens. See plan.json in ' + out);
const mib = bytes => Math.round(bytes / 1048576);
console.log('Plan:', memory.fitted_ctx_tokens, 'tokens, KV', memory.resolved_kv_format,
            'PLE', memory.resolved_ple_io, 'spill', memory.resolved_spill_mode);
if (memory.spill_mode_fallback_reason) console.log(memory.spill_mode_fallback_reason);
console.log('Experts in RAM:', mib(memory.expert_ram_bytes), 'MiB, mapped:',
            mib(memory.expert_mmap_bytes), 'MiB');
for (const card of memory.cards) {
    console.log('GPU', card.device_id, 'expert cache:', mib(card.expert_vram_bytes),
                'MiB, estimated free:', mib(card.estimated_free_vram_bytes), 'MiB');
}
if (mode === '--plan-only') process.exit(0);

if ((split || profile) && memory.resolved_spill_mode !== 'hybrid') fail('Split serving requires hybrid spill.');
if (serve) {
    const server = spawnSync(exe, ['serve', ...flags, '--host', '127.0.0.1', '--port', '18075',
        '--model-id', 'qwen4-sm75'], { stdio: 'inherit' });
    if (server.error) fail(server.error.message);
    process.exit(server.status ?? 1);
}

if (mode === '--boundary') {
    const { boundary } = await import('./sm75_boundary.mjs');
    await boundary(exe, flags, out, run);
    process.exit(0);
}

if (childRun || mode === '--bench-no-cache' || mode === '--bench-256' || mode === '--bench' || mode === '--bench-bf16') {
    const { runLocal } = await import('./bench_sm75.mjs');
    const summary = await runLocal(exe, flags, out, chunk ? 'prefix' : replay, paired);
    if (childRun) {
        writeFileSync(join(out, 'summary.json'), JSON.stringify(summary, null, 2));
        process.exit(summary.passed ? 0 : 2);
    }
    process.exit(0);
}

const prompts = join(out, 'prompts.json');
const report = join(out, 'generation.json');
writeFileSync(prompts, JSON.stringify([{ name: 'capital', prompt:
    'What is the capital of France? Reply with just the city name.' }]));
const generated = run('validate', ['--prompts', prompts, '--gen-tokens', '64',
                                   '--temperature', '0', '--json', report]);
if (generated.status !== 0 || !existsSync(report)) {
    fail('Generation failed (' + generated.status + ')\n' +
         generated.stdout.slice(-1000) + '\n' + generated.stderr.slice(-2000));
}
const { items, model_id, gpu_name } = JSON.parse(readFileSync(report, 'utf8'));
const row = items?.[0];
if (!row?.token_ids?.length) fail('No tokens generated. Check validate.log.');
console.log(model_id, gpu_name, 'prompt:', row.prompt_tokens, 'generated:', row.generated_tokens,
            'TTFT:', row.ttft_s, 's, prefill:', row.prefill_s, 's, decode:', row.decode_s, 's');
console.log('Output:', JSON.stringify(row.content || row.raw_text));
if (!/^paris[.!]?$/i.test(row.content?.trim() || '')) {
    fail('Expected Paris in the final answer. Inspect generation.json for truncation or incorrect output.');
}
console.log('PASS greedy smoke test');
