import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { measure, compareActivations } from './bench_spill.mjs';

import { readKvPages, primeKv } from './bench_sm75.mjs';

test('require unique live KV gauges for the server alias', () => {
    const mapped = 'seppia_kv_mapped_pages{model="sm75-test"} 128';
    const reserved = mapped.replace('mapped', 'reserved');
    const metrics = [mapped, reserved, mapped.replace('test', 'other')].join('\r\n');
    assert.equal(readKvPages(metrics, 'sm75-test'), '128/128');
    assert.throws(() => readKvPages(mapped, 'sm75-test'), /reserved/);
    assert.throws(() => readKvPages(metrics + '\n' + mapped, 'sm75-test'), /ambiguous/);
});

test('prime requests full admission and verifies live metrics', async t => {
    const model = 'sm75-test';
    let tokens = 1824;
    t.mock.method(globalThis, 'fetch', async (url, opts) => {
        if (String(url).endsWith('/metrics')) return new Response(
            'seppia_kv_mapped_pages{model="sm75-test"} 128\nseppia_kv_reserved_pages{model="sm75-test"} 128');
        const req = JSON.parse(opts.body);
        assert.equal(req.max_tokens, 1);
        assert.equal(req.messages[0].content, ' x'.repeat(1800));
        return Response.json({usage: {prompt_tokens: tokens}});
    });
    const prime = () => primeKv('http://localhost/v1', model, {});
    assert.deepEqual(await prime(), {tokens, pages: '128/128'});
    tokens = 47;
    await assert.rejects(prime(), /prompt length/);
});

function fixture(t) {
    const dir = mkdtempSync(join(tmpdir(), 'sm75-'));
    t.after(() => rmSync(dir, { recursive: true, force: true }));
    writeFileSync(join(dir, 'plan.json'), JSON.stringify({
        resolved_spill_mode: 'hybrid', resolved_ple_io: 'mmap', fitted_ctx_tokens: 2048,
        resolved_kv_format: 'int8', cards: [{ expert_vram_bytes: 1199 * 1048576 }]
    }));
    const runs = [2400, 2440, 2500].map(firstTextMs => ({
        check: 'pass', text: 'sample', request: { messages: ['copy'] }, usage: { prompt_tokens: 228, completion_tokens: 128 },
        kvBefore: '128/128', kvAfter: '128/128', firstTextMs, elapsed: firstTextMs/1000 + 127/16.74
    }));
    writeFileSync(join(dir, 'benchmark.json'), JSON.stringify({ suite: 'copy-v2', rows: [{}, ...runs] }));
    const lines = ['spill-moe hybrid active'];
    let count = 0;
    for (const n of [47, 228, 228, 228]) {
        for (let i = 0; i < 40; i++) {
            lines.push('[sm75-moe] gate_up ' + (i < 6 ? 'q8_0' : 'q5_k') + ' ' + n);
            lines.push('[sm75-moe] down q6_k ' + n);
        }
        lines.push('[sm75-selective] prompt=' + n + ' layers=40 cpu_delta=0');
        for (let i = 0; i < (n === 47 ? 1 : 127); i++)
            lines.push('[sm75-spill] rows=1 cpu_misses=' + (++count) + ' workers=5');
    }
    return { dir, log: lines.join('\n') };
}

test('selective prefill and CPU decode on all measured prompts', t => {
    const { dir, log } = fixture(t);
    const r = measure(dir, 'split', log);
    assert.equal(r.native228, 240);
    assert.equal(r.firstMs, 2440);
    assert.equal(r.decodeRate.toFixed(2), '16.74');
    assert.equal(r.workers, 5);
    assert.throws(() => measure(dir, 'hybrid', log), /leaked/);
});

test('reject incomplete or mixed execution paths', t => {
    const { dir, log } = fixture(t);
    for (const bad of [
        log.replace('cpu_delta=0', 'cpu_delta=1'),
        log.replace('rows=1', 'rows=8'),
        log.replace('down q6_k 228', 'missing'),
        log.replaceAll('sm75-selective', 'missing'),
        log.replaceAll(/cpu_misses=\d+/g, 'cpu_misses=0'),
        log + '\nmoe_prefill_bf16_fallback'
    ]) assert.throws(() => measure(dir, 'split', bad));
});

test('overlap requires both banks on every projection, including warmup', t => {
    const { dir, log } = fixture(t);
    const both = log.replaceAll('[sm75-moe]', '[sm75-overlap] batches=8\n[sm75-moe]');
    assert.equal(measure(dir, 'overlap', both).native228, 240);
    assert.throws(() => measure(dir, 'split', both), /leaked/);
    assert.throws(() => measure(dir, 'overlap', log), /double-buffered/);
    assert.throws(() => measure(dir, 'overlap', both.replace('batches=8', 'batches=1')), /double-buffered/);
});

test('cache trials verify reserve, warmup policy and copied bytes', t => {
    const { dir, log } = fixture(t);
    const stats = [47, 228, 228, 228].map(prompt =>
        '[sm75-warm] prompt=' + prompt + ' retain=0 bytes=1048576 us=2300').join('\n');
    const warm = log + '\n' + stats;
    assert.throws(() => measure(dir, 'larger', warm), /reserve/);
    writeFileSync(join(dir, 'plan.json'), JSON.stringify({
        resolved_spill_mode: 'hybrid', resolved_ple_io: 'mmap', fitted_ctx_tokens: 2048,
        resolved_kv_format: 'int8', cards: [{ expert_vram_bytes: 1711 * 1048576, vram_floor_bytes: 384 * 1048576 }]
    }));
    assert.equal(measure(dir, 'larger', warm).warmMs, 2.3);
    assert.equal(measure(dir, 'larger', warm).warmMiB, 1);
    assert.throws(() => measure(dir, 'retain', warm), /warmup policy/);
    const retain = warm.replaceAll('retain=0', 'retain=1');
    assert.throws(() => measure(dir, 'retain', retain), /warmup policy/);
    assert.equal(measure(dir, 'retain', retain.replaceAll('bytes=1048576', 'bytes=0')).warmMiB, 0);
});

test('retain comparison requires actual dispatch, same cache, workers and outputs', t => {
    function arm(mode, mib = 1712) {
        const {dir, log} = fixture(t);
        writeFileSync(join(dir, 'flags.json'), '["--spill-mode","hybrid","--kv-grow","on"]');
        writeFileSync(join(dir, 'plan.json'), JSON.stringify({
            resolved_spill_mode: 'hybrid', resolved_ple_io: 'mmap', fitted_ctx_tokens: 2048,
            kv_initial_mapped_pages: 128, kv_reserved_pages: 128,
            resolved_kv_format: 'int8', cards: [{ expert_vram_bytes: mib * 1048576, vram_floor_bytes: 384 * 1048576 }]
        }));
        const audit = ['qwen4: PLE io=mmap (14.31 GiB)',
            'engine: batch pool slots=1 kv_pages=128/128 (free=1039 MiB)',
            '[sm75-selective] prompt=32 layers=40 cpu_delta=0',
            '[sm75-warm] prompt=32 retain=1 bytes=0 us=1',
            ...['q5_k','q6_k'].map(f => '[sm75-avx2] weight=' + f + ' activation=' + mode),
            'seppia serve: ready model=sm75-test', log, ...[47,228,228,228].map(n =>
            '[sm75-warm] prompt=' + n + ' retain=1 bytes=0 us=5')].join('\n');
        assert.throws(() => measure(dir, mode, audit.replace('io=mmap', 'io=direct')), /runtime PLE/);
        assert.throws(() => measure(dir, mode, audit.replace('seppia serve: ready', 'missing')), /warmup/);
        assert.throws(() => measure(dir, mode, audit.replace('q6_k activation=', 'other activation=')), /dispatch/);
        assert.throws(() => measure(dir, mode, audit.replace('workers=5', 'workers=4')), /workers/);
        for (const pages of ['0/128', '1/1', '129/128', '128/256', 'unknown'])
            assert.throws(() => measure(dir, mode, audit.replace('128/128', pages)), /KV pages/);
        assert.throws(() => measure(dir, mode, audit.replace('prompt=32', 'prompt=16')), /warmup/);
        assert.throws(() => measure(dir, mode, audit.replace('engine:', 'engine: batch pool kv_pages=1/128\nengine:')), /KV pages/);
        const file = join(dir, 'benchmark.json');
        const original = readFileSync(file, 'utf8');
        const primed = audit.replace(log, 'start id=p prompt=1824\r\n[sm75-selective] prompt=256 layers=40 cpu_delta=0\nstart id=w prompt=47\n' + log);
        writeFileSync(file, JSON.stringify({...JSON.parse(original), kvPrime: {tokens: 1824, pages: '128/128'}}));
        assert.equal(measure(dir, mode, primed.replace('128/128', '57/128')).primeTokens, 1824);
        assert.throws(() => measure(dir, mode, audit), /KV prime/);
        writeFileSync(file, original);
        for (const key of ['kvBefore', 'kvAfter']) {
            const data = JSON.parse(original);
            data.rows[2][key] = key === 'kvBefore' ? '127/128' : undefined;
            writeFileSync(file, JSON.stringify(data));
            assert.throws(() => measure(dir, mode, audit), /KV residency/);
        }
        writeFileSync(file, original);
        const elastic = audit.replace('128/128', '1/128').replaceAll('prompt=32', 'prompt=16');
        const result = measure(dir, mode, mode === 'fp32' ? audit : elastic);
        assert.equal(result.kvPages, '128/128');
        assert.equal(result.startupTokens, mode === 'fp32' ? 32 : 16);
        return result;
    }
    const fp = arm('fp32'), q = arm('q8_k');
    assert.equal(compareActivations(fp, q).decodeRate, 0);
    assert.throws(() => compareActivations(fp, {...q, kvPages: '1/128'}), /KV residency/);
    assert.throws(() => compareActivations(fp, arm('q8_k', 1700)), /cache/);
    writeFileSync(join(q.dir, 'benchmark.json'), JSON.stringify({rows: [{}, {text:'changed'}]}));
    assert.throws(() => compareActivations(fp, q), /greedy/);
});

import { dellProfile } from './dell_sm75.mjs';

test('Dell retain defaults and explicit FP32 preserve the same execution policy', () => {
    const profile = dellProfile('--serve', {});
    assert.deepEqual(profile, {
        SEPPIA_SM75_Q8_K: '1', SEPPIA_SM75_WORKERS: '6', SEPPIA_SM75_RETAIN_CACHE: '1',
        SEPPIA_SM75_GPU_PREFILL: '1', SEPPIA_SM75_OVERLAP: '0'
    });
    for (const mode of [undefined, '--plan-only', '--serve-retain'])
        assert.deepEqual(dellProfile(mode, {}), profile);
    const fp32 = {...profile, SEPPIA_SM75_Q8_K: '0'};
    assert.deepEqual(dellProfile('--serve-fp32', profile), fp32);
    assert.deepEqual(dellProfile('--serve', fp32), fp32);
    assert.equal(dellProfile('--serve', {SEPPIA_SM75_WORKERS: '4'}).SEPPIA_SM75_WORKERS, '4');
    for (const mode of ['--bench-no-cache', '--serve-hybrid', '--serve-larger', '--boundary'])
        assert.equal(dellProfile(mode, {}), null);
    assert.ok(schedule('abba').every(t => t.workers === 6 && t.reserve === 512));
});

import {schedule, aggregate, summarize} from './tune_sm75.mjs';
import {parseGpu} from './sm75_telemetry.mjs';

test('balanced order, six-request medians and full Q8_K grid', () => {
    assert.deepEqual(schedule('abba').map(t => t.arm), ['fp32','q8_k','q8_k','fp32']);
    assert.throws(() => schedule('abba',7));
    assert.equal(new Set(schedule('sweep').map(t => t.workers+'-'+t.reserve)).size,12);
    const r = aggregate([6,3,2,1,4,5].map(x => ({firstTextMs:100*x,elapsed:10})));
    assert.equal(r.firstMs,350);
    assert.equal(r.pooled,12.8);
});

test('telemetry excludes startup and unavailable sensors', () => {
    const sample = parseGpu('1320, 7001, 63, [N/A], 52, 71, 5612, 532');
    const r = summarize([{source:'gpu',ms:15,...sample},{source:'gpu',ms:1,gpuC:30}],
        [{startMs:10,endMs:20}]);
    assert.equal(r.gpuSamples,1);
    assert.equal(r.gpuC.min,63);
    assert.equal(r.gpuW,undefined);
});
