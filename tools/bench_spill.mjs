// Run sequentially so the two servers never compete for the 6 GiB GPU.
import { spawnSync } from 'node:child_process';
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const read = (dir, name) => JSON.parse(readFileSync(join(dir, name), 'utf8'));
const median = xs => [...xs].sort((a,b) => a-b)[1];

export function measure(dir, mode, log) {
    const plan = read(dir, 'plan.json');
    const { suite, rows } = read(dir, 'benchmark.json');
    const runs = rows.slice(1);
    if (plan.resolved_spill_mode !== mode || plan.fitted_ctx_tokens !== 2048 ||
        plan.resolved_kv_format !== 'int8' || /spill_mode_gpu_fallback|moe_prefill_bf16_fallback/.test(log))
        throw Error('Unexpected plan or runtime fallback in ' + dir);
    if (suite !== 'copy-v2' || runs.length !== 3 || runs.some(r => r.check !== 'pass' ||
        r.usage.prompt_tokens !== 228 || r.usage.completion_tokens !== 128 ||
        r.usage.prompt_tokens_details?.cached_tokens > 0 || !(r.elapsed > 0) ||
        !(r.firstTextMs > 0 && r.firstTextMs < r.elapsed * 1000)))
        throw Error('Expected three valid uncached 228/128 requests in ' + dir);
    const samples = [...log.matchAll(/\[sm75-spill\] rows=(\d+) cpu_misses=(\d+) workers=(\d+)/g)];
    let previous = 0, active = 0, single = 0;
    for (const [, n, value] of samples) {
        if (+value < previous) throw Error('CPU miss counter reset');
        if (+n === 1) {
            single++;
            if (+value > previous) active++;
        }
        previous = +value;
    }
    if (mode === 'hybrid' && (!log.includes('spill-moe hybrid active') || single < 3 * 126 || active < 128))
        throw Error('No verified hybrid CPU miss activity in ' + dir);
    if (mode === 'gpu' && (samples.length || log.includes('spill-moe hybrid active')))
        throw Error('Baseline used CPU spill');
    const projections = [...log.matchAll(/\[sm75-moe\] (gate_up|down) (q5_k|q6_k|q8_0) 228\b/g)];
    if (mode === 'gpu' && ['gate_up','down'].some(side =>
        projections.filter(m => m[1] === side).length !== 120))
        throw Error('Native baseline coverage incomplete');
    return {
        dir, mode, ple: plan.resolved_ple_io, cacheMiB: Math.round(plan.cards[0].expert_vram_bytes / 1048576),
        firstMs: median(runs.map(r => r.firstTextMs)),
        decodeRate: median(runs.map(r => 127 / (r.elapsed - r.firstTextMs/1000))),
        medianRate: median(runs.map(r => 128 / r.elapsed)),
        pooled: 384 / runs.reduce((s,r) => s + r.elapsed, 0),
        native228: projections.length, activeWindows: active, cpuMissCounter: previous, workers: Number(samples.at(-1)?.[3] ?? 0)
    };
}

export function compare(script, model, out) {
    if (process.env.SEPPIA_SM75_MOE_BF16 === '1') throw Error('Unset SEPPIA_SM75_MOE_BF16 first');
    const results = [];
    for (const mode of ['gpu', 'hybrid']) {
        console.log('Running', mode, 'copy-v2 on a fresh server. Output follows after shutdown.');
        const child = spawnSync(process.execPath, [script, model, '--bench-no-cache'], {
            encoding: 'utf8', maxBuffer: 32*1024*1024,
            env: { ...process.env, SEPPIA_SM75_BENCH_SPILL: mode,
                   SEPPIA_SM75_AUDIT_MOE: '1', SEPPIA_SM75_AUDIT_SPILL: '1' }
        });
        if (child.error) throw child.error;
        const log = child.stdout + '\n' + child.stderr;
        writeFileSync(join(out, mode + '.log'), log);
        console.log(log.replace(/^\[sm75-(?:moe|spill)\].*\r?\n/gm, '').trim());
        if (child.status !== 0) throw Error(mode + ' failed. No comparison. See ' + out);
        const dir = /^Run directory: (.+)$/m.exec(child.stdout)?.[1]?.trim();
        if (!dir) throw Error('Missing run directory');
        results.push(measure(dir, mode, log));
    }
    const [gpu, hybrid] = results;
    if (gpu.ple !== hybrid.ple) throw Error('PLE modes differ. No comparison.');
    const delta = {};
    for (const key of ['firstMs','decodeRate','medianRate','pooled'])
        delta[key] = +(100 * (hybrid[key]/gpu[key] - 1)).toFixed(2);
    writeFileSync(join(out,'comparison.json'), JSON.stringify({ gpu, hybrid, deltaPercent: delta }, null, 2));
    console.table(results.map(({dir, ...r}) => Object.fromEntries(Object.entries(r).map(([k,v]) =>
        [k, typeof v === 'number' ? +v.toFixed(2) : v]))));
    console.log('Hybrid vs GPU, % (lower firstMs is better):', delta);
    console.log('Comparison saved in', out);
}
