// Compare local OpenAI-compatible servers with the same serial requests.
import { spawn } from 'node:child_process';
import { mkdirSync, mkdtempSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';
import { randomUUID } from 'node:crypto';

// Rotate the starting paragraph so requests do not share a long cached prefix.
const paragraphs = [
    'The ferry reached the island just before sunrise. A baker carried two baskets down the wooden ramp while the crew unloaded a small green tractor. Across the harbor, three children stood on the rocks and watched a seal swim between the boats. By the time the market opened, the fog had lifted and the hills were visible again.',
    'At noon the librarian found a folded map inside an old book about trains. Someone had marked a trail in blue pencil and drawn a tiny star beside the river. She called the local museum and learned that a railway bridge once crossed the water there. Its last passenger train ran on a cold morning in March.',
    'Rain began to fall as the team finished the last section of the garden wall. Luis put the tools in the shed and covered the fresh mortar with a sheet of plastic. His sister brought hot tea from the kitchen. They sat under the porch roof and made a list of plants to buy at the nursery on Saturday.'
];
const targets = ['A quiet morning in the city.', ...paragraphs.map((_, i) =>
    [...paragraphs.slice(i), ...paragraphs.slice(0, i)].join(' '))];
const prompts = targets.map(t => 'Copy the following passage exactly. Return only the passage, without quotes or commentary.\n\n' + t);
export const librarianPrompt = prompts[2];
const normalize = s => s.trim().replace(/\s+/g, ' ');

function check(row, target) {
    const answer = normalize(row.text);
    if (row.reasoning.trim() || row.usage?.completion_tokens_details?.reasoning_tokens > 0)
        return 'unexpected reasoning';
    if (answer.length < 256 || !target.startsWith(answer)) return 'incorrect or short copy';
    if (row.usage?.completion_tokens !== 128) return 'expected 128 reported tokens';
    if (row.finish !== 'length') return 'expected length finish';
    return 'pass';
}

function prefixLength(a, b) {
    let n = 0;
    while (n < a.length && a[n] === b[n]) n++;
    return n;
}

export function readKvPages(metrics, model) {
    const lines = metrics.split(/\r?\n/);
    function gauge(kind) {
        const prefix = 'seppia_kv_' + kind + '_pages{model="' + model + '"} ';
        const matches = lines.filter(line => line.startsWith(prefix));
        const value = matches[0]?.slice(prefix.length).trim();
        if (matches.length !== 1 || !/^\d+$/.test(value))
            throw Error('Missing or ambiguous KV ' + kind + ' gauge for ' + model);
        return Number(value);
    }
    return gauge('mapped') + '/' + gauge('reserved');
}

async function checkKv(base, model, headers, phase, attempts = 1) {
    let pages;
    for (let attempt = 0; attempt < attempts; ++attempt) {
        const res = await fetch(new URL('/metrics', base), {
            headers, signal: AbortSignal.timeout(3000), redirect: 'error'
        });
        if (!res.ok) throw Error('KV audit /metrics HTTP ' + res.status);
        pages = readKvPages(await res.text(), model);
        if (pages === '128/128') return pages;
        if (attempt + 1 < attempts) await sleep(100);
    }
    throw Error('Expected 128/128 live KV pages ' + phase + ', saw ' + pages + '. No comparison.');
}

// Admission includes 256 tokens of headroom. A short warmup fits partial pools
// such as 57/128 and never triggers growth. Prime every paired arm identically.
export async function primeKv(base, model, headers) {
    const res = await fetch(base + '/chat/completions', {
        method: 'POST', headers, redirect: 'error', signal: AbortSignal.timeout(300000),
        body: JSON.stringify({ model, messages: [{role: 'user', content: ' x'.repeat(1800)}],
            reasoning_effort: 'none', temperature: 0, max_tokens: 1, stream: false })
    });
    if (!res.ok) throw Error('KV prime HTTP ' + res.status + ' ' + (await res.text()).slice(-500));
    const tokens = (await res.json()).usage?.prompt_tokens;
    if (!Number.isInteger(tokens) || tokens < 1792 || tokens >= 2048)
        throw Error('Unexpected KV prime prompt length ' + tokens);
    const pages = await checkKv(base, model, headers, 'after KV prime', 12);
    console.log('Untimed KV prime', tokens, 'tokens, live pages', pages);
    return {tokens, pages};
}

async function benchmark(base, model, out, key, replay = false, auditKv = false) {
    const headers = { 'Content-Type': 'application/json' };
    if (key) headers.Authorization = 'Bearer ' + key;
    const kvPrime = auditKv ? await primeKv(base, model, headers) : undefined;
    const rows = [];
    const prefix = replay === 'prefix' || replay === 'reference';
    const order = prefix ? [2] : replay ? [2, 1, 2, 3] : [0, 1, 2, 3];
    for (const i of order) {
        const prompt = prompts[i];
        const request = { model, messages: [{ role: 'user', content: prompt }],
            reasoning_effort: 'none', temperature: 0, max_tokens: i && !prefix ? 128 : 16, stream: true,
            stream_options: { include_usage: true } };
        const kvBefore = auditKv && i ? await checkKv(base, model, headers, 'before run ' + i, i === 1 ? 12 : 1) : null;
        const startMs = Date.now();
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
        row.expected = targets[i];
        row.check = i ? check(row, targets[i]) : 'warmup';
        const answer = normalize(text);
        const matched = prefixLength(answer, targets[i]);
        if (kvBefore) {
            row.startMs = startMs;
            row.endMs = startMs + Math.round(end - start);
            row.kvBefore = kvBefore;
            row.kvAfter = await checkKv(base, model, headers, 'after run ' + i);
            console.log('Live KV run', i, row.kvBefore, '->', row.kvAfter);
        }
        row.promptIndex = i;
        row.matchChars = matched;
        row.mismatch = matched === answer.length ? null : {
            offset: matched, expected: targets[i].slice(matched, matched + 40),
            actual: answer.slice(matched, matched + 40)
        };
        if (prefix) {
            row.check = matched === answer.length && matched >= 16 && !reasoning.trim() &&
                !(usage?.completion_tokens_details?.reasoning_tokens > 0) &&
                tokens === 16 && finish === 'length' ? 'pass' : 'prefix failed';
        }
        rows.push(row);
        writeFileSync(join(out, 'benchmark.json'), JSON.stringify({ suite: prefix ? 'prefix-v1' : replay ? 'replay-v1' : 'copy-v2', base, model, kvPrime, rows }, null, 2));
        console.log(replay ? 'Step ' + rows.length + ' passage ' + ' ABC'[i] : i ? 'Run ' + i : 'Warmup', 'prompt', usage?.prompt_tokens ?? '?',
            'generated', tokens ?? '?', 'first text', Math.round(row.firstTextMs), 'ms',
            'total', elapsed.toFixed(2), 's', row.totalRate?.toFixed(2) ?? '?', 'end-to-end tok/s',
            'finish', finish ?? '?', row.check);
        if (row.mismatch && i) console.warn('First difference:', JSON.stringify(row.mismatch));
        if (i && row.check !== 'pass') console.warn('Sample:', JSON.stringify((text || reasoning).slice(0, 160)));
    }
    if (prefix) {
        const row = rows[0];
        const summary = { passed: row.check === 'pass', matched: row.matchChars,
            prompt: row.usage?.prompt_tokens, output: row.text.slice(0, 100) };
        // Keep the original streaming path as the control. Requesting logits may change dispatch.
        if (replay === 'prefix') {
            try {
                const { stream_options, ...body } = row.request;
                const response = await fetch(base + '/chat/completions', {
                    method: 'POST', headers, redirect: 'error', signal: AbortSignal.timeout(300000),
                    body: JSON.stringify({ ...body, stream: false, logprobs: true, top_logprobs: 5 })
                });
                const data = await response.json();
                writeFileSync(join(out, 'trace.json'), JSON.stringify(data, null, 2));
                if (!response.ok) throw Error(data.error?.message || 'HTTP ' + response.status);
                const choice = data.choices[0];
                const trace = choice.logprobs?.content || [];
                const traced = normalize(choice.message.content || '');
                summary.traceAgrees = traced === normalize(row.text);
                summary.traceCached = data.usage?.prompt_tokens_details?.cached_tokens ?? null;
                console.log('Trace:', JSON.stringify(trace.slice(0, 6).map(t => t.token)));
                if (!summary.traceAgrees) console.warn('Trace output:', JSON.stringify(traced.slice(0, 100)));
                if (!trace.length) throw Error('No logprobs returned');
                let decoded = '';
                for (const token of trace) {
                    decoded += token.token;
                    if (!targets[2].startsWith(normalize(decoded))) {
                        console.log('Mismatch candidates:', JSON.stringify(token.top_logprobs?.map(
                            t => [t.token, t.logprob])));
                        break;
                    }
                }
            } catch (err) {
                summary.traceError = err.message;
                console.warn('Optional trace failed:', err.message);
            }
        }
        console.log('Prefix:', JSON.stringify(summary));
        return summary;
    }
    if (replay) {
        const first = normalize(rows[0].text);
        const repeat = normalize(rows[2].text);
        const identical = first === repeat;
        const summary = {
            checks: rows.map(r => r.check),
            matchedChars: rows.map(r => r.matchChars),
            cachedTokens: rows.map(r => r.usage?.prompt_tokens_details?.cached_tokens ?? null),
            sameB: identical, sharedBChars: prefixLength(first, repeat),
            passed: identical && rows.every(r => r.check === 'pass')
        };
        console.log('Replay:', JSON.stringify(summary));
        return summary;
    }
    const measured = rows.slice(1);
    const median = name => measured.map(r => r[name]).sort((a,b) => a-b)[1];
    if (measured.every(r => r.check === 'pass')) {
        const seconds = measured.reduce((sum, r) => sum + r.elapsed, 0);
        const tokens = measured.reduce((sum, r) => sum + r.usage.completion_tokens, 0);
        console.log('Pooled end-to-end:', (tokens / seconds).toFixed(2), 'tok/s over', tokens, 'tokens in', seconds.toFixed(2), 's');
        console.log('Median first text:', Math.round(median('firstTextMs')), 'ms');
        console.log('Median end-to-end:', median('totalRate').toFixed(2), 'tok/s');
    } else {
        throw Error('Invalid copy-v2 run. No comparison. Inspect benchmark.json in ' + out);
    }
    console.log('Last output sample:', (measured.at(-1).text || measured.at(-1).reasoning).slice(0, 120));
}

export async function runLocal(exe, flags, out, replay = false, auditKv = false) {
    const model = 'sm75-' + randomUUID();
    const base = 'http://127.0.0.1:18075/v1';
    const key = process.env.SEPPIA_API_KEY;
    const stop = auditKv && process.env.SEPPIA_SM75_TELEMETRY === '1'
        ? (await import('./sm75_telemetry.mjs')).monitor(out) : null;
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
                if (typeof replay === 'function') return await replay(base, model, key);
                return await benchmark(base, model, out, key, replay, auditKv);
            }
            if (res && res.status !== 503) throw Error('Model discovery HTTP ' + res.status);
            await sleep(1000);
        }
        throw Error('Seppia readiness timeout');
    } finally {
        stop?.();
        if (child.pid && child.exitCode === null && !child.signalCode) {
            child.kill();
            await Promise.race([stopped, sleep(5000, null, { ref: false })]);
            if (child.exitCode === null && !child.signalCode) child.kill('SIGKILL');
        }
    }
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
    const [base, model, mode] = process.argv.slice(2);
    if (!/^http:\/\/(127\.0\.0\.1|localhost):\d+\/v1$/.test(base) || !model || (mode && mode !== '--prefix'))
        throw Error('Usage: node tools/bench_sm75.mjs http://127.0.0.1:PORT/v1 MODEL_ID [--prefix]');
    const dir = fileURLToPath(new URL('../build/sm75/', import.meta.url));
    mkdirSync(dir, { recursive: true });
    const out = mkdtempSync(join(dir, 'external-'));
    console.log('Run directory:', out);
    const result = await benchmark(base, model, out, process.env.SM75_API_KEY,
        mode === '--prefix' ? 'reference' : false);
    if (result && !result.passed) process.exitCode = 2;
}
