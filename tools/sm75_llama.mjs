// Start one private CPU reference using the GGUF recorded by --boundary.
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { createServer } from 'node:net';
import { randomUUID } from 'node:crypto';
import { setTimeout as sleep } from 'node:timers/promises';
import { join } from 'node:path';
import { openSync, closeSync } from 'node:fs';
import { librarianPrompt } from './bench_sm75.mjs';

export async function llamaReference(exe, file, ids, out, save) {
    const host = '127.0.0.1';
    const probe = createServer();
    probe.listen(0, host);
    await once(probe, 'listening');
    const { port } = probe.address();
    await new Promise(resolve => probe.close(resolve));
    const base = 'http://' + host + ':' + port;
    const alias = 'sm75-' + randomUUID();
    const args = ['-m', file, '-ngl', '0', '-c', '2048', '-np', '1', '--host', host,
                  '--port', String(port), '--alias', alias];
    save('launch', { exe, args });
    const log = join(out, 'llama.log');
    console.log('Launching llama-server with zero GPU layers:', file, '\nLog:', log);
    const fd = openSync(log, 'w');
    let child;
    try {
        child = spawn(exe, args, { stdio: ['ignore', fd, fd] });
    } finally {
        closeSync(fd);
    }
    const stopped = new Promise(resolve => child.once('close', resolve));
    let failure;
    child.on('error', err => { failure = err; });
    async function post(path, body) {
        const res = await fetch(base + path, { method: 'POST', redirect: 'error',
            headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
            signal: AbortSignal.timeout(600000) });
        if (!res.ok) throw Error(path + ' HTTP ' + res.status + ' ' + (await res.text()).slice(-300));
        return res.json();
    }
    try {
        const deadline = Date.now() + 300000;
        while (true) {
            if (failure) throw failure;
            if (child.exitCode !== null || child.signalCode) throw Error('llama-server exited. Inspect ' + log);
            if (Date.now() >= deadline) throw Error('Server readiness timeout. Inspect ' + log);
            const res = await fetch(base + '/health', { redirect: 'error',
                signal: AbortSignal.timeout(1500) }).catch(() => null);
            if (res?.ok) break;
            await sleep(500);
        }
        const models = await fetch(base + '/v1/models', { redirect: 'error', signal: AbortSignal.timeout(5000) });
        if (!models.ok || !(await models.json()).data?.some(m => m.id === alias))
            throw Error('Could not verify the private llama-server instance.');
        const decoded = await post('/detokenize', { tokens: ids });
        save('decoded', decoded);
        if (!decoded.content?.includes(librarianPrompt) || !decoded.content.endsWith('At noon'))
            throw Error('Captured IDs do not decode to the passage and prefix. Inspect decoded.json.');
        console.log('Verified passage and At noon prefix. Replaying', ids.length, 'IDs.');
        const data = await post('/completion', { prompt: ids, temperature: 0, n_predict: 4,
            cache_prompt: false, return_tokens: true, stream: false });
        save('llama', data);
        if (data.truncated || data.tokens_evaluated !== ids.length || !data.content || !data.tokens?.length)
            throw Error('Unverified raw replay. Inspect llama.json.');
        const third = (await post('/detokenize', { tokens: [data.tokens[0]] })).content;
        return { mode: 'llama.cpp raw IDs', prompt: data.tokens_evaluated, third,
            token: data.tokens[0], text: data.content, expectedPrefix: /^ the\b/.test(data.content) };
    } finally {
        if (child.pid && child.exitCode === null && !child.signalCode) {
            child.kill();
            await Promise.race([stopped, sleep(5000, null, { ref: false })]);
            if (child.exitCode === null && !child.signalCode) child.kill('SIGKILL');
        }
    }
}
