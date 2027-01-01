import { dell } from './dell_sm75.mjs';
// Run sequentially so the servers never compete for the 6 GiB GPU.
import { spawnSync } from 'node:child_process';
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const read = (dir, name) => JSON.parse(readFileSync(join(dir, name), 'utf8'));
const median = xs => [...xs].sort((a,b) => a-b)[1];

export function measure(dir, arm, log, {workers = 5, reserve = 384} = {}) {
    const paired = arm === 'fp32' || arm === 'q8_k';
    const mode = paired ? 'retain' : arm;
    const plan = read(dir, 'plan.json');
    const { suite, rows, kvPrime } = read(dir, 'benchmark.json');
    const runs = rows.slice(1);
    const larger = mode === 'larger' || mode === 'retain';
    const splitMode = larger || mode === 'split' || mode === 'overlap';
    const expected = splitMode ? 'hybrid' : mode;
    if (plan.resolved_spill_mode !== expected || plan.fitted_ctx_tokens !== 2048 ||
        plan.resolved_kv_format !== 'int8' || /spill_mode_gpu_fallback|moe_prefill_bf16_fallback/.test(log))
        throw Error('Unexpected plan or runtime fallback in ' + dir);
    if (suite !== 'copy-v2' || runs.length !== 3 || runs.some(r => r.check !== 'pass' ||
        r.usage.prompt_tokens !== 228 || r.usage.completion_tokens !== 128 ||
        r.usage.prompt_tokens_details?.cached_tokens > 0 || !(r.elapsed > 0) ||
        !(r.firstTextMs > 0 && r.firstTextMs < r.elapsed * 1000)))
        throw Error('Expected three valid uncached 228/128 requests in ' + dir);
    // Startup calibration can exercise both AVX2 formats and a synthetic prefill.
    const ready = log.indexOf('seppia serve: ready model=');
    let requests = ready < 0 ? log : log.slice(ready);
    if (paired && kvPrime) {
        // Chunked prime markers are separate from the four copy-v2 requests.
        const start = requests.search(/^start id=\S+ prompt=47\b/m);
        if (kvPrime.pages !== '128/128' || !Number.isInteger(kvPrime.tokens) ||
            kvPrime.tokens < 1792 || kvPrime.tokens >= 2048 ||
            start < 0 || !requests.slice(0, start).includes('[sm75-selective] prompt='))
            throw Error('Missing verified KV prime in ' + dir);
        requests = requests.slice(start);
    }
    const samples = [...requests.matchAll(/\[sm75-spill\] rows=(\d+) cpu_misses=(\d+) workers=(\d+)/g)];
    const residency = kvPrime ? {primeTokens: kvPrime.tokens} : {};
    if (paired) {
        if (ready < 0) throw Error('Missing server readiness after startup warmup');
        const startup = log.slice(0, ready);
        const pools = [...startup.matchAll(/engine: batch pool [^\r\n]*?\bkv_pages=(\d+)\/(\d+)\b/g)];
        if (plan.kv_reserved_pages !== 128 || pools.length !== 1 || pools[0][2] !== '128' ||
            +pools[0][1] < 1 || +pools[0][1] > 128)
            throw Error('Expected 128 reserved KV pages in ' + dir);
        const warm = [...startup.matchAll(/\[sm75-selective\] prompt=(\d+) layers=40 cpu_delta=0/g)];
        if (warm.length !== 1 || +warm[0][1] !== Math.min(32, +pools[0][1] * 16))
            throw Error('Unexpected GPU startup warmup in ' + dir);
        if (runs.some(r => r.kvBefore !== '128/128' || r.kvAfter !== '128/128'))
            throw Error('Missing full live KV residency in ' + dir);
        residency.initialKV = pools[0][1] + '/' + pools[0][2];
        residency.kvPages = runs[0].kvBefore;
        residency.startupTokens = +warm[0][1];
        const io = [...log.matchAll(/qwen4: PLE io=(\w+) \(/g)];
        if (io.length !== 1 || io[0][1] !== 'mmap')
            throw Error('Expected runtime PLE mmap, saw ' + (io[0]?.[1] ?? 'no mode') + ' in ' + dir);
        const actual = [...log.matchAll(/\[sm75-avx2\] weight=(\w+) activation=(\w+)/g)];
        if (actual.map(m => m[1]).sort().join() !== 'q5_k,q6_k' || actual.some(m => m[2] !== arm))
            throw Error('Unverified AVX2 dispatch for ' + arm);
        if (samples.some(m => +m[3] !== workers) || plan.resolved_ple_io !== 'mmap')
            throw Error('Expected ' + workers + ' Dell workers and mmap PLE');
    }
    let previous = 0, active = 0, single = 0;
    for (const [, n, value] of samples) {
        if (+value < previous) throw Error('CPU miss counter reset');
        if (+n === 1) {
            single++;
            if (+value > previous) active++;
        }
        previous = +value;
    }
    if (expected === 'hybrid' && (!log.includes('spill-moe hybrid active') || single < 3 * 126 || active < 128))
        throw Error('No verified hybrid CPU miss activity in ' + dir);
    if (mode === 'gpu' && (samples.length || log.includes('spill-moe hybrid active')))
        throw Error('Baseline used CPU spill');
    const projections = [...requests.matchAll(/\[sm75-moe\] (gate_up|down) (q5_k|q6_k|q8_0) 228\b/g)];
    const selective = [...requests.matchAll(/\[sm75-selective\] prompt=(\d+) layers=(\d+) cpu_delta=(\d+)/g)];
    const warmStats = [...requests.matchAll(/\[sm75-warm\] prompt=(\d+) retain=(\d+) bytes=(\d+) us=(\d+)/g)];
    if (larger && plan.cards[0].vram_floor_bytes !== reserve * 1048576)
        throw Error('Expected ' + reserve + ' MiB VRAM reserve');
    if (larger || warmStats.length) {
        if (!splitMode || warmStats.map(m => m[1]).join(',') !== '47,228,228,228' ||
            warmStats.some(m => +m[2] !== Number(mode === 'retain') ||
                (mode === 'retain' && +m[3] !== 0)))
            throw Error('Unexpected cache warmup policy');
    }
    const pipeline = [...requests.matchAll(/\[sm75-overlap\] batches=(\d+)/g)];
    if (mode !== 'overlap' && pipeline.length) throw Error('Overlap leaked into a control');
    if (splitMode) {
        if (selective.map(m => m[1]).join(',') !== '47,228,228,228' ||
            selective.some(m => m[2] !== '40' || m[3] !== '0') ||
            samples.some(m => m[1] !== '1') || log.includes('spill_prefill_decode_fallback'))
            throw Error('GPU prefill not verified for warmup and all three requests in ' + dir);
        const warm = [...requests.matchAll(/\[sm75-moe\] (gate_up|down) (q5_k|q6_k|q8_0) 47\b/g)];
        requireNative(warm, 'split warmup');
        if (warm.at(-1).index > selective[0].index) throw Error('Late warmup projection');
        // Each prefill ends before its decode windows. Exclude any pending
        // step from the previous request by using the next prefill as a fence.
        for (const [i, marker] of selective.entries()) {
            if (mode === 'overlap') {
                const dispatches = pipeline.filter(m => m.index > (selective[i-1]?.index ?? -1)
                    && m.index < marker.index);
                if (dispatches.length !== 80 || dispatches.some(m => +m[1] < 2))
                    throw Error('Missing double-buffered projections for prompt ' + i);
            }
            if (!i) continue;  // Warmup can stop after any number of tokens.
            requireNative(projections.filter(m => m.index > selective[i-1].index &&
                m.index < marker.index), 'split prompt ' + i);
            const windows = samples.filter(m => m.index > marker.index &&
                m.index < (selective[i+1]?.index ?? requests.length));
            if (windows.length < 126 || +windows.at(-1)[2] <= +windows[0][2])
                throw Error('Missing CPU decode activity after split prefill ' + i);
        }
    } else if (selective.length) throw Error('Selective prefill leaked into a baseline');
    if (mode !== 'hybrid') {
        if (projections.length !== 240) throw Error('Native coverage incomplete');
        for (let i = 0; i < 3; i++) requireNative(projections.slice(i*80, i*80+80), mode);
    }
    return {
        dir, mode: arm, ple: plan.resolved_ple_io, cacheMiB: Math.round(plan.cards[0].expert_vram_bytes / 1048576),
        ...residency,
        ...(warmStats.length ? {
            warmMiB: median(warmStats.slice(1).map(m => +m[3] / 1048576)),
            warmMs: median(warmStats.slice(1).map(m => +m[4] / 1000))
        } : {}),
        firstMs: median(runs.map(r => r.firstTextMs)),
        decodeRate: median(runs.map(r => 127 / (r.elapsed - r.firstTextMs/1000))),
        medianRate: median(runs.map(r => 128 / r.elapsed)),
        pooled: 384 / runs.reduce((s,r) => s + r.elapsed, 0),
        native228: projections.length, activeWindows: active, cpuMissCounter: previous, workers: Number(samples.at(-1)?.[3] ?? 0)
    };
}

function requireNative(records, name) {
    if (records.length !== 80 || records.filter(r => r[1] === 'gate_up').length !== 40 ||
        !['q5_k','q6_k','q8_0'].every(f => records.some(r => r[2] === f)))
        throw Error('Native coverage incomplete for ' + name);
}

function difference(result, base) {
    const delta = {};
    for (const key of ['firstMs','decodeRate','medianRate','pooled'])
        delta[key] = +(100 * (result[key]/base[key] - 1)).toFixed(2);
    return delta;
}

export function compareActivations(fp32, q8k) {
    const a = fp32.dir, b = q8k.dir;
    if (fp32.primeTokens !== q8k.primeTokens) throw Error('KV prime lengths differ');
    if (fp32.workers !== q8k.workers) throw Error('Worker counts differ');
    if ([fp32, q8k].some(r => r.kvPages !== '128/128'))
        throw Error('Unverified KV residency');
    const cache = dir => read(dir, 'plan.json').cards[0].expert_vram_bytes;
    const flags = read(a, 'flags.json');
    if (!flags.some((f, i) => f === '--kv-grow' && flags[i+1] === 'on') || flags.includes('--no-kv-grow'))
        throw Error('Expected elastic KV growth');
    if (!(cache(a) > 0) || cache(a) !== cache(b) ||
        JSON.stringify(read(a, 'flags.json')) !== JSON.stringify(read(b, 'flags.json')))
        throw Error('Expert cache or launch flags differ');
    const rows = dir => read(dir, 'benchmark.json').rows.slice(1);
    const ref = rows(a);
    for (const [i, r] of rows(b).entries()) {
        if (!r.text || r.text !== ref[i].text ||
            JSON.stringify(r.request.messages) !== JSON.stringify(ref[i].request.messages))
            throw Error('Prompt or greedy output differs on run ' + (i + 1));
    }
    return difference(q8k, fp32);
}

export function compare(script, model, out, trial = '--bench-spill') {
    if (process.env.SEPPIA_SM75_MOE_BF16 === '1') throw Error('Unset SEPPIA_SM75_MOE_BF16 first');
    const results = [];
    const modes = trial === '--bench-q8k' ? ['fp32', 'q8_k'] :
        trial === '--bench-residency' ? ['split', 'larger', 'retain'] :
        trial === '--bench-overlap' ? ['split', 'overlap'] :
        trial === '--bench-split' ? ['gpu', 'hybrid', 'split'] : ['gpu', 'hybrid'];
    for (const arm of modes) results.push(runArm(script, model, out, arm));
    if (results.some(r => r.ple !== results[0].ple)) throw Error('PLE modes differ. No comparison.');
    const report = Object.fromEntries(results.map(r => [r.mode, r]));
    const { gpu, hybrid, split, overlap, larger, retain } = report;
    if (larger) {
        if (larger.cacheMiB <= split.cacheMiB || retain.cacheMiB !== larger.cacheMiB)
            throw Error('Expected a larger, matched expert cache in both experimental arms');
        report.largerVsSplitPercent = difference(larger, split);
        report.retainVsLargerPercent = difference(retain, larger);
        report.retainVsSplitPercent = difference(retain, split);
    }
    if (report.q8_k) {
        report.q8kVsFp32Percent = compareActivations(report.fp32, report.q8_k);
        console.log('PASS matched retain plans, live KV 128/128 before and after every timed request and three identical greedy outputs.');
        console.log('Q8_K vs FP32, % (lower firstMs is better)', report.q8kVsFp32Percent);
    }
    if (gpu) report.deltaPercent = difference(hybrid, gpu);
    if (split && gpu) {
        report.splitVsGpuPercent = difference(split, gpu);
        report.splitVsHybridPercent = difference(split, hybrid);
    }
    if (overlap) report.overlapVsSplitPercent = difference(overlap, split);
    const targets = r => ({ firstMsAtMost2440: r.firstMs <= 2440, decodeAtLeast16_74: r.decodeRate >= 16.74 });
    if (larger) report.targets = { split: targets(split), larger: targets(larger), retain: targets(retain) };
    else if (split) report.targets = targets(overlap ?? split);
    writeFileSync(join(out,'comparison.json'), JSON.stringify(report, null, 2));
    console.table(results.map(({dir, ...r}) => Object.fromEntries(Object.entries(r).map(([k,v]) =>
        [k, typeof v === 'number' ? +v.toFixed(2) : v]))));
    if (gpu) console.log('Hybrid vs GPU, % (lower firstMs is better):', report.deltaPercent);
    if (larger) {
        console.log('Larger vs split, %:', report.largerVsSplitPercent);
        console.log('Retain vs larger, %:', report.retainVsLargerPercent);
        console.log('Retain vs split, %:', report.retainVsSplitPercent);
        console.table(report.targets);
    } else if (overlap) {
        console.log('Overlap vs split, %:', report.overlapVsSplitPercent);
        console.log('Overlap targets:', report.targets);
    } else if (split) {
        console.log('Split vs GPU, %:', report.splitVsGpuPercent);
        console.log('Split vs hybrid, %:', report.splitVsHybridPercent);
        console.log('Split targets:', report.targets);
    }
    console.log('Comparison saved in', out);
}

export function runArm(script, model, out, arm, {workers, reserve, telemetry = false} = {}) {
    const paired = arm === 'fp32' || arm === 'q8_k';
    workers ??= paired ? dell.workers : 5;
    reserve ??= paired ? dell.reserve : 384;
    const mode = paired ? 'retain' : arm;
    const larger = mode === 'larger' || mode === 'retain';
    const selective = larger || mode === 'split' || mode === 'overlap';
    console.log('Running', arm, 'copy-v2 on a fresh server. Output follows after shutdown.');
    const child = spawnSync(process.execPath, [script, model, '--bench-no-cache'], {
        encoding: 'utf8', maxBuffer: 32*1024*1024,
        env: { ...process.env, ...(paired ? {
                   SEPPIA_SM75_WORKERS: String(workers), SEPPIA_SM75_TRIAL_RESERVE: reserve + 'M',
                   SEPPIA_SM75_TELEMETRY: telemetry ? '1' : '0' } : {}), SEPPIA_SM75_Q8_K: arm === 'q8_k' ? '1' : '0',
               SEPPIA_SM75_BENCH_MMAP: paired ? '1' : '0',
               SEPPIA_SM75_BENCH_SPILL: selective ? 'hybrid' : mode,
               SEPPIA_SM75_BENCH_LARGER: larger ? '1' : '0',
               SEPPIA_SM75_RETAIN_CACHE: mode === 'retain' ? '1' : '0',
               SEPPIA_SM75_OVERLAP: mode === 'overlap' ? '1' : '0',
               SEPPIA_SM75_GPU_PREFILL: selective ? '1' : '0',
               SEPPIA_SM75_AUDIT_MOE: '1', SEPPIA_SM75_AUDIT_SPILL: '1' }
    });
    if (child.error) throw child.error;
    const log = child.stdout + '\n' + child.stderr;
    writeFileSync(join(out, arm + '.log'), log);
    if (!telemetry || child.status !== 0) console.log(log.replace(/^\[sm75-(?:moe|spill|overlap)\].*\r?\n/gm, '').trim());
    if (child.status !== 0) throw Error(arm + ' failed. No comparison. See ' + out);
    const dir = /^Run directory: (.+)$/m.exec(child.stdout)?.[1]?.trim();
    if (!dir) throw Error('Missing run directory');
    return measure(dir, arm, log, {workers, reserve});
}
