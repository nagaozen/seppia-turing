// Summarize a single uncached 230-token Qwen4 prefill. A spike is a lead, not proof.
export function summarize(csv, ids) {
    const stages = new Map();
    for (const line of csv.trim().split(/\r?\n/)) {
        const [pos, layer, stage, rms, peak, bad] = line.split(',');
        const key = layer + '/' + stage;
        if (!stages.has(key)) stages.set(key, new Map());
        const rows = stages.get(key);
        const i = Number(pos);
        if (!Number.isInteger(i) || i < 0 || i >= ids.length || rows.has(i) ||
            ![rms, peak, bad].every(x => Number.isFinite(Number(x))))
            throw Error('Unexpected or repeated trace row: ' + line);
        rows.set(i, { pos: i, id: ids[i], rms: +rms, peak: +peak, bad: +bad });
    }
    const last = ids.length - 1;
    const records = [];
    const previous = Array(ids.length);
    let firstBad = null;
    for (const [stage, rows] of stages) {
        if (rows.size !== ids.length) throw Error('Incomplete trace at ' + stage);
        const sorted = [...rows.values()].map(r => r.rms).sort((a,b) => a-b);
        const median = sorted[Math.floor(sorted.length / 2)];
        for (const row of rows.values()) {
            const ratio = row.rms / Math.max(median, 1e-30);
            const jump = ratio / Math.max(previous[row.pos] ?? 1, 1e-30);
            previous[row.pos] = ratio;
            const record = { stage, ...row, relative: +ratio.toPrecision(4), jump: +jump.toPrecision(4) };
            if (!firstBad && (row.bad || !row.rms)) firstBad = record;
            records.push(record);
        }
    }
    if (!stages.has('0/embed') || !stages.has('39/moe')) throw Error('Missing Qwen4 trace endpoints');
    const target = records.filter(r => r.pos === last);
    const largest = (list, field) => list.reduce((a,b) => a[field] >= b[field] ? a : b);
    return { stages: stages.size, firstBad, largestRelative: largest(records, 'relative'),
        lastJump: largest(target, 'jump'), lastPeak: largest(target, 'relative'), final: target.at(-1) };
}
