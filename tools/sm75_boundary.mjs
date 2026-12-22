// Hold the checkpoint, chat template and token IDs fixed across decode/prefill splits.
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { librarianPrompt, runLocal } from './bench_sm75.mjs';

export async function boundary(exe, flags, out, run) {
    const prompts = join(out, 'boundary-prompts.json');
    const report = join(out, 'boundary-tokens.json');
    writeFileSync(prompts, JSON.stringify([{ name: 'librarian', prompt: librarianPrompt }]));
    const result = run('validate', ['--prompts', prompts, '--effort', 'none',
        '--temperature', '0', '--gen-tokens', '2', '--json', report]);
    if (result.status !== 0) throw Error('Token capture failed: ' + result.stderr.slice(-1200));
    const row = JSON.parse(readFileSync(report, 'utf8')).items[0];
    const ids = row.prompt_ids;
    const generated = row.token_ids;
    console.log('Capture:', JSON.stringify({ prompt: ids.length, generated, text: row.raw_text }));
    if (ids.length !== 228 || generated.length !== 2 || row.raw_text !== 'At noon') {
        throw Error('Capture differs from the 228-token reproduction. Inspect boundary-tokens.json.');
    }

    await runLocal(exe, flags, out, async (base, model, key) => {
        const headers = { 'Content-Type': 'application/json' };
        if (key) headers.Authorization = 'Bearer ' + key;
        const rows = [];
        for (const split of [0, 1, 2]) {
            const prompt = ids.concat(generated.slice(0, split));
            const request = { model, prompt, temperature: 0, logprobs: 5, max_tokens: 6 - split,
                              stream: false };
            const res = await fetch(base + '/completions', {
                method: 'POST', headers, body: JSON.stringify(request),
                signal: AbortSignal.timeout(180000), redirect: 'error'
            });
            const raw = await res.text();
            writeFileSync(join(out, 'split-' + split + '.json'), raw);
            if (!res.ok) throw Error('Completion HTTP ' + res.status + ': ' + raw.slice(-500));
            const { choices, usage } = JSON.parse(raw);
            const lp = choices[0].logprobs;
            if (usage?.prompt_tokens !== prompt.length || !lp?.tokens?.length)
                throw Error('Unexpected prompt length or missing logprobs at split ' + split);
            const i = 2 - split;
            const tokens = lp.tokens;
            const prefixOK = ['At', ' noon'].slice(split).every((t, j) => tokens[j] === t);
            const cached = usage.prompt_tokens_details?.cached_tokens ?? null;
            const entry = {
                split, prompt: prompt.length, cached, tokens, prefixOK,
                third: prefixOK ? tokens[i] ?? null : null,
                logprob: prefixOK ? lp.token_logprobs?.[i] ?? null : null,
                candidates: prefixOK ? lp.top_logprobs?.[i] ?? null : null
            };
            rows.push(entry);
            console.log('Split:', JSON.stringify(entry));
            writeFileSync(join(out, 'boundary.json'), JSON.stringify(rows, null, 2));
            if (split === 0 && !prefixOK)
                throw Error('Raw completion did not reproduce the two-token prefix. Stop comparison.');
        }
        const comparable = rows.every(r => r.prefixOK && r.third != null && r.cached === 0);
        console.log('Boundary:', JSON.stringify({ comparable, third: rows.map(r => r.third),
            reproduced: rows[0].third === 'caria', expected: ' the' }));
    });
}
