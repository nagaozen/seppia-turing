// Compare local OpenAI-compatible servers with the same serial requests.
import { spawn } from 'node:child_process';
import { mkdirSync, mkdtempSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';
import { randomUUID } from 'node:crypto';

const prompts = [
    'Warmup. Count upwards from 1, separating numbers with commas.',
    'Alpha. Count upwards from 100 to 300, separating numbers with commas.',
    'Bravo. Count upwards from 200 to 400, separating numbers with commas.',
    'Charlie. Count upwards from 300 to 500, separating numbers with commas.'
];

async function benchmark(base, model, out, key) {
    const headers = { 'Content-Type': 'application/json' };
    if (key) headers.Authorization = 'Bearer ' + key;
    const rows = [];
    for (const [i, prompt] of prompts.entries()) {
        const request = { model, messages: [{ role: 'user', content: prompt }],
            temperature: 0, max_tokens: i ? 128 : 16, stream: true,
            stream_options: { include_usage: true } };
        const start = performance.now();
        const res = await fetch(base + '/chat/completions', {
            method: 'POST', headers, body: JSON.stringify(request),
            signal: AbortSignal.timeout(300000), redirect: 'error'
        });
        if (!res.ok) throw Error('HTTP ' + res.status + ' ' + (await res.text()).slice(-500));
        let first, usage, timings, finish, done = false, pending = '', text = '', reasoning = '';
        for await (const chunk of res.body.pipeThrough(new TextDecoderStream())) {
            const lines = (pending + chunk).split('\n');
            pending = lines.pop();
            for (const line of lines) {
                if (!line.startsWith('data:')) continue;
                const data = line.slice(5).trim();
                if (data === '[DONE]') { done = true; break; }
                if (!data) continue;
                const event = JSON.parse(data);
                if (event.error) throw Error(JSON.stringify(event.error));
                usage = event.usage ?? usage;
                timings = event.timings ?? timings;
                const choice = event.choices?.[0];
                finish = choice?.finish_reason ?? finish;
                const delta = choice?.delta;
                text += delta?.content || '';
                reasoning += delta?.reasoning_content || delta?.reasoning || '';
                if (text || reasoning) first ??= performance.now();
            }
            if (done) break;
        }
        const end = performance.now();
        if (!first || (!done && !finish)) throw Error('Empty or interrupted stream');
        const tokens = usage?.completion_tokens;
        const elapsed = (end - start) / 1000;
        const row = { request, usage, timings, finish, text, reasoning, elapsed,
            firstTextMs: first - start, totalRate: tokens > 0 ? tokens / elapsed : null };
        rows.push(row);
        writeFileSync(join(out, 'benchmark.json'), JSON.stringify({ base, model, rows }, null, 2));
        console.log(i ? 'Run ' + i : 'Warmup', 'prompt', usage?.prompt_tokens ?? '?',
            'generated', tokens ?? '?', 'first text', Math.round(row.firstTextMs), 'ms',
            'total', elapsed.toFixed(2), 's', row.totalRate?.toFixed(2) ?? '?', 'end-to-end tok/s',
            'finish', finish ?? '?');
    }
    const measured = rows.slice(1);
    const median = name => measured.map(r => r[name]).sort((a,b) => a-b)[1];
    console.log('Median first text:', Math.round(median('firstTextMs')), 'ms');
    if (measured.every(r => r.usage?.completion_tokens === 128)) {
        console.log('Median end-to-end:', median('totalRate').toFixed(2), 'tok/s');
    } else {
        console.warn('Incomplete or missing token counts. Skipping fixed-length comparison.');
    }
    console.log('Last output sample:', (measured.at(-1).text || measured.at(-1).reasoning).slice(0, 120));
}

export async function runLocal(exe, flags, out) {
    const model = 'sm75-' + randomUUID();
    const base = 'http://127.0.0.1:18075/v1';
    const key = process.env.SEPPIA_API_KEY;
    const child = spawn(exe, ['serve', ...flags, '--host', '127.0.0.1', '--port', '18075',
                              '--model-id', model], { stdio: 'inherit' });
    let failure;
    child.on('error', err => { failure = err; });
    const stopped = new Promise(resolve => child.once('close', resolve));
    try {
        for (let n = 0; n < 300; n++) {
            if (failure) throw failure;
            if (child.exitCode !== null || child.signalCode) throw Error('Seppia exited before ready');
            const res = await fetch(base + '/models', { signal: AbortSignal.timeout(1500),
                headers: key ? { Authorization: 'Bearer ' + key } : {}, redirect: 'error'
            }).catch(() => null);
            if (res?.ok) {
                if (!(await res.json()).data?.some(m => m.id === model)) throw Error('Port 18075 in use');
                return await benchmark(base, model, out, key);
            }
            if (res && res.status !== 503) throw Error('Model discovery HTTP ' + res.status);
            await sleep(1000);
        }
        throw Error('Seppia readiness timeout');
    } finally {
        if (child.pid && child.exitCode === null && !child.signalCode) {
            child.kill();
            await Promise.race([stopped, sleep(5000, null, { ref: false })]);
            if (child.exitCode === null && !child.signalCode) child.kill('SIGKILL');
        }
    }
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
    const [base, model] = process.argv.slice(2);
    if (!/^http:\/\/(127\.0\.0\.1|localhost):\d+\/v1$/.test(base) || !model)
        throw Error('Usage: node tools/bench_sm75.mjs http://127.0.0.1:PORT/v1 MODEL_ID');
    const dir = fileURLToPath(new URL('../build/sm75/', import.meta.url));
    mkdirSync(dir, { recursive: true });
    const out = mkdtempSync(join(dir, 'external-'));
    console.log('Run directory:', out);
    await benchmark(base, model, out, process.env.SM75_API_KEY);
}
