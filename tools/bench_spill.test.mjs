import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { measure } from './bench_spill.mjs';

function fixture(t) {
    const dir = mkdtempSync(join(tmpdir(), 'sm75-'));
    t.after(() => rmSync(dir, { recursive: true, force: true }));
    writeFileSync(join(dir, 'plan.json'), JSON.stringify({
        resolved_spill_mode: 'hybrid', resolved_ple_io: 'mmap', fitted_ctx_tokens: 2048,
        resolved_kv_format: 'int8', cards: [{ expert_vram_bytes: 1199 * 1048576 }]
    }));
    const runs = [2400, 2440, 2500].map(firstTextMs => ({
        check: 'pass', usage: { prompt_tokens: 228, completion_tokens: 128 },
        firstTextMs, elapsed: firstTextMs/1000 + 127/16.74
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
