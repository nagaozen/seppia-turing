import { dell } from './dell_sm75.mjs';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { runArm, compareActivations } from './bench_spill.mjs';

const rows = r => JSON.parse(readFileSync(join(r.dir,'benchmark.json'),'utf8')).rows.slice(1);
const median = values => {
    const sorted = [...values].sort((a,b) => a-b);
    return (sorted[(sorted.length-1)>>1] + sorted[sorted.length>>1])/2;
};
export function aggregate(data) {
    return {
        firstMs: median(data.map(r => r.firstTextMs)),
        decodeRate: median(data.map(r => 127/(r.elapsed - r.firstTextMs/1000))),
        pooled: 128*data.length/data.reduce((sum,r) => sum+r.elapsed,0)
    };
}

export function schedule(mode, workers=dell.workers, reserve=dell.reserve) {
    if (mode === 'abba' && [3,4,5,6].includes(workers) && [384,512,640].includes(reserve))
        return ['fp32','q8_k','q8_k','fp32'].map(arm => ({arm,workers,reserve}));
    if (mode === 'sweep') {
        // Interleave settings so a single reserve or worker count never runs in a block.
        return Array.from({length:12}, (_,i) => ({
            arm:'q8_k', workers:[5,3,6,4][i%4], reserve:[384,512,640][i%3]
        }));
    }
    throw Error('Invalid mode or worker/reserve setting');
}

export function summarize(samples, runs) {
    const live = samples.filter(s => !s.error && runs.some(r => r.startMs <= s.ms && s.ms <= r.endMs));
    const out = {gpuSamples:0,hostSamples:0};
    for (const s of live) out[s.source+'Samples']++;
    for (const key of new Set(live.flatMap(s => Object.keys(s)))) {
        if (key === 'ms') continue;
        const values = live.map(s => s[key]).filter(Number.isFinite);
        if (values.length) out[key] = {min:Math.min(...values),median:median(values),max:Math.max(...values)};
    }
    return out;
}

function main([model,mode,label='idle',w=dell.workers,v=dell.reserve,...extra]) {
    if (!model || !['abba','sweep'].includes(mode) || !/^[\w-]{1,40}$/.test(label) ||
        extra.length || (mode === 'sweep' && process.argv.length > 5))
        throw Error('Usage: node tools/tune_sm75.mjs MODEL abba|sweep [LABEL] [WORKERS RESERVE_MiB for abba]');
    const trials = schedule(mode,+w,+v);
    const root = fileURLToPath(new URL('../build/sm75/',import.meta.url));
    mkdirSync(root,{recursive:true});
    const out = mkdtempSync(join(root,mode+'-'+label+'-'));
    console.log('Report directory',out);
    const report = {label,mode,trials,results:[]};
    const save = () => writeFileSync(join(out,'report.json'),JSON.stringify(report,null,2));
    const script = fileURLToPath(new URL('./qwen4_sm75.mjs',import.meta.url));
    const results = report.results;
    let reference;
    for (const [i,t] of trials.entries()) {
        const dir = join(out,String(i+1));
        mkdirSync(dir);
        console.log(i+1,'/',trials.length,t);
        const result = runArm(script,model,dir,t.arm,{...t,telemetry:true});
        const data = rows(result);
        const outputs = JSON.stringify(data.map(r => [r.request.messages,r.text]));
        reference ??= outputs;
        if (outputs !== reference) throw Error('Greedy output or prompt changed in '+dir);
        const file = join(result.dir,'telemetry.jsonl');
        const samples = existsSync(file) ? readFileSync(file,'utf8').split(/\r?\n/).filter(Boolean).map(JSON.parse) : [];
        result.telemetry = summarize(samples,data);
        if (!result.telemetry.gpuSamples || !result.telemetry.hostSamples)
            console.warn('Incomplete hardware telemetry. Inspect',file);
        result.reserve = t.reserve;
        results.push(result);
        save();
        console.table(results.map(r => ({
            mode:r.mode, workers:r.workers, reserve:r.reserve, cache:r.cacheMiB,
            firstMs:Math.round(r.firstMs), decode:+r.decodeRate.toFixed(2), pooled:+r.pooled.toFixed(2),
            gpuMHz:r.telemetry.gpuMHz?.median, gpuC:r.telemetry.gpuC?.max,
            cpuMHz:r.telemetry.cpuMHz?.median, videoPct:r.telemetry.videoDecodePct?.max,
            sharedMiB:Math.round(r.telemetry.sharedBytes?.max/1048576) || undefined
        })));
    }
    if (mode === 'abba') {
        const [a,b,c,d] = results;
        for (const trial of [b,c,d]) compareActivations(a,trial);
        report.fp32 = aggregate([...rows(a),...rows(d)]);
        report.q8_k = aggregate([...rows(b),...rows(c)]);
        report.deltaPct = Object.fromEntries(Object.keys(report.fp32).map(k =>
            [k,+(100*(report.q8_k[k]/report.fp32[k]-1)).toFixed(2)]));
        console.table({fp32:report.fp32,q8_k:report.q8_k,deltaPct:report.deltaPct});
    } else {
        const best = [...results].sort((a,b) => b.pooled-a.pooled)[0];
        report.candidate = {workers:best.workers,reserve:best.reserve};
        console.log('Confirm highest pooled throughput with abba:',report.candidate);
    }
    report.complete = true;
    save();
    console.log('Saved',join(out,'report.json'));
}
if (process.argv[1] === fileURLToPath(import.meta.url)) main(process.argv.slice(2));
