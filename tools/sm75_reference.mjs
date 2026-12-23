// Compare the same 230 input IDs, avoiding chat template and tokenizer differences.
import { spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { librarianPrompt, runLocal } from './bench_sm75.mjs';

const [folder, target, requested] = process.argv.slice(2);
const embed = target === '--embed';
const llama = target === '--llama';
const trace = target === '--trace';
const verify = target === '--verify';
const base = embed || llama || trace || verify ? undefined : target;
if (!folder || (base && !/^http:\/\/(127\.0\.0\.1|localhost):\d+\/v1$/.test(base)))
    throw Error('Usage: node tools/sm75_reference.mjs RUN_DIR [--verify | --trace | --llama [EXE] | --embed | http://127.0.0.1:PORT/v1 [MODEL_ID]]');
const read = name => JSON.parse(readFileSync(join(resolve(folder), name), 'utf8'));
const row = read('boundary-tokens.json').items[0];
const ids = [...row.prompt_ids, ...row.token_ids];
if (row.prompt_ids.length !== 228 || row.raw_text !== 'At noon' ||
    row.token_ids.join(',') !== '1597,35915' || !ids.every(i => Number.isSafeInteger(i) && i >= 0))
    throw Error('Expected the 228-token librarian capture followed by [1597,35915].');
const saved = read('boundary.json').find(r => r.split === 2);
if (saved?.prompt !== ids.length || !saved.prefixOK || saved.cached !== 0 || !saved.third)
    throw Error('Missing uncached split 2 control.');
const dir = fileURLToPath(new URL('../build/sm75/', import.meta.url));
const out = mkdtempSync(join(dir, 'reference-'));
console.log('Run directory:', out);
const save = (name, data) => writeFileSync(join(out, name + '.json'), JSON.stringify(data, null, 2));
const results = { original: { third: saved.third, logprob: saved.logprob } };

async function query(url, model, key, name) {
    const headers = { 'Content-Type': 'application/json' };
    if (key) headers.Authorization = 'Bearer ' + key;
    const options = { headers, redirect: 'error' };
    if (!model) {
        const res = await fetch(url + '/models', { ...options, signal: AbortSignal.timeout(15000) });
        if (!res.ok) throw Error('Model discovery HTTP ' + res.status + '. Supply MODEL_ID.');
        const models = (await res.json()).data.map(m => m.id);
        if (models.length !== 1) throw Error('Specify a model ID from ' + JSON.stringify(models));
        model = models[0];
    }
    console.log('Testing', name, model);
    const body = { model, prompt: ids, temperature: 0, max_tokens: 4, stream: false, logprobs: 5 };
    const send = () => fetch(url + '/completions', { ...options, method: 'POST',
        body: JSON.stringify(body), signal: AbortSignal.timeout(180000) });
    let response = await send();
    if (name === 'external' && [400, 422, 501].includes(response.status)) {
        await response.text();
        delete body.logprobs;
        response = await send();
    }
    const raw = await response.text();
    const data = response.ok ? JSON.parse(raw) : null;
    if (name === 'external' && ([400,404,405,422,501].includes(response.status) ||
        (response.ok && (data?.usage?.prompt_tokens !== ids.length || !data?.choices?.[0]?.text)))) {
        console.warn('Raw IDs unavailable or unverified. Falling back to a chat-template control.');
        const chat = await fetch(url + '/chat/completions', { ...options, method: 'POST',
            signal: AbortSignal.timeout(180000), body: JSON.stringify({ model, temperature: 0,
                stream: false, reasoning_effort: 'none', max_tokens: 16,
                messages: [{ role: 'user', content: librarianPrompt }] }) });
        if (!chat.ok) throw Error('Chat HTTP ' + chat.status + ': ' + (await chat.text()).slice(-300));
        const doc = await chat.json();
        save('chat', doc);
        const text = doc.choices?.[0]?.message?.content;
        return { mode: 'chat only', prompt: doc.usage?.prompt_tokens, text,
                 expectedPrefix: text ? text.trimStart().startsWith('At noon the librarian') : null };
    }
    if (!response.ok) throw Error('Raw token replay HTTP ' + response.status + ': ' + raw.slice(-300));
    save(name, data);
    const choice = data.choices?.[0];
    const count = data.usage?.prompt_tokens;
    if (count !== ids.length || typeof choice?.text !== 'string' || !choice.text)
        throw Error('Check raw token support. Reported prompt tokens: ' + count);
    const lp = choice.logprobs;
    return { mode: 'raw IDs', prompt: count, cached: data.usage?.prompt_tokens_details?.cached_tokens ?? null,
        text: choice.text, third: lp?.tokens?.[0] ?? null, logprob: lp?.token_logprobs?.[0] ?? null,
        expectedPrefix: lp?.tokens?.[0] != null ? lp.tokens[0] === ' the' : /^ the\b/.test(choice.text) };
}

if (llama) {
    const file = resolve(read('flags.json')[0]);
    if (!existsSync(file)) throw Error('Original GGUF missing: ' + file);
    const { llamaReference } = await import('./sm75_llama.mjs');
    results.llama = await llamaReference(requested || 'llama-server', file, ids, out, save);
} else if (base) {
    results.external = await query(base, requested, process.env.SM75_API_KEY, 'external');
} else {
    const file = read('flags.json')[0];
    const exe = join(dir, process.platform === 'win32' ? 'seppia.exe' : 'seppia');
    if (!existsSync(file) || !existsSync(exe)) throw Error('Original GGUF or CLI missing.');
    function planPlacement(name, ctx, reserve) {
        const flags = [resolve(file), '--ctx', String(ctx), '--prefill-chunk', '128', '--max-batch', '1',
            '--vram-budget', 'auto', '--moe-host-budget', 'auto', '--spill-mode', 'auto',
            '--embed-host', name === 'gpuEmbed' ? 'off' : 'on', '--quant', 'kv=int8',
            '--ple-io', name === 'directPle' ? 'direct' : 'mmap', '--kv-host-budget', 'off',
            '--kv-disk', 'off', '--drafter', 'none', '--no-vision', '--no-cuda-graphs'];
        if (reserve) flags.push('--vram-reserve', reserve);
        const plan = spawnSync(exe, ['plan', ...flags, '--json'], { encoding: 'utf8' });
        if (plan.error) throw plan.error;
        if (!plan.stdout) throw Error(plan.stderr.slice(-500));
        const memory = JSON.parse(plan.stdout);
        save(name + '-plan-' + ctx + '-' + (reserve || 'auto'), { flags, memory });
        if (plan.status !== 0 || !memory.is_feasible) return { error: memory.reject_reason || plan.stderr.slice(-500) || 'Plan failed' };
        if (memory.is_embed_host !== (name !== 'gpuEmbed') ||
            memory.resolved_ple_io !== (name === 'directPle' ? 'direct' : 'mmap'))
            throw Error('Planner did not select requested placement. Inspect saved plan.');
        const cacheMiB = Math.round(memory.cards[0].expert_vram_bytes / 1048576);
        if (memory.fitted_ctx_tokens !== ctx || memory.resolved_kv_format !== 'int8')
            throw Error('Unexpected context or KV format. Inspect saved plan.');
        return { flags, cacheMiB, ctx, reserve: reserve || 'auto' };
    }

    function selectPair() {
        // Preserve the normal WDDM floor when possible. Never disable the reserve.
        for (const [ctx, reserve] of [[2048], [512], [2048, '512M'], [512, '512M']]) {
            const gpuEmbed = planPlacement('gpuEmbed', ctx, reserve);
            if (gpuEmbed.error) {
                console.log('GPU plan', ctx, reserve || 'auto', gpuEmbed.error);
                if (!gpuEmbed.error.includes('insufficient primary VRAM')) throw Error(gpuEmbed.error);
                continue;
            }
            const hostEmbed = planPlacement('hostEmbed', ctx, reserve);
            if (hostEmbed.error) throw Error(hostEmbed.error);
            console.log('Matched plans', ctx, 'tokens, reserve', reserve || 'auto');
            return { gpuEmbed, hostEmbed };
        }
        throw Error('No GPU embedding plan fits. See saved plans.');
    }

    const pair = embed ? selectPair() : null;
    if (trace) process.env.SEPPIA_SM75_TRACE = join(out, 'layers.csv');
    if (verify) delete process.env.SEPPIA_SM75_TRACE;
    for (const name of verify ? ['untraced'] : trace ? ['trace'] : pair ? Object.keys(pair) : ['gpuEmbed', 'directPle']) {
        try {
            const placement = pair ? pair[name] : planPlacement(name, 2048);
            if (placement.error) throw Error(placement.error);
            const { flags, cacheMiB, ctx, reserve } = placement;
            const result = await runLocal(exe, flags, out, (url, model, key) => query(url, model, key, name));
            results[name] = { ctx, reserve, cacheMiB, ...result };
            if (verify) {
                // Preserve the control even if the independent benchmark fails.
                save('comparison', results);
                console.log('Untraced replay:', JSON.stringify(results[name]));
                if (result.cached !== 0 || result.third !== ' the' ||
                    result.text.trimStart() !== 'the librarian found a')
                    throw Error('Uncached four-token replay did not match llama.cpp. Skipping benchmark.');
                console.log('PASS untraced replay. Starting copy-v2 on a fresh server.');
                await runLocal(exe, flags, out);
                results.copyV2 = 'pass';
            }
            if (trace) {
                if (result.cached !== 0) throw Error('Expected uncached replay');
                const { summarize } = await import('./sm75_layers.mjs');
                const summary = summarize(readFileSync(process.env.SEPPIA_SM75_TRACE, 'utf8'), ids);
                save('layers', summary);
                console.log('Layers:', JSON.stringify(summary));
            }
        } catch (err) {
            results[name] = { ...results[name], error: err.message };
            process.exitCode = 2;
        }
        console.log(name, JSON.stringify(results[name]));
    }
}
save('comparison', results);
console.log('Reference:', JSON.stringify(results));
