// Run from the clean PR worktree in x64 VS Developer PowerShell or Linux.
import {spawn, spawnSync, execFileSync} from 'node:child_process';
import {resolve, join} from 'node:path';
import {pathToFileURL} from 'node:url';
import {existsSync, writeFileSync, mkdirSync, mkdtempSync, readFileSync, openSync, closeSync} from 'node:fs';
import assert from 'node:assert/strict';

const [mode, arg, extra] = process.argv.slice(2);
const win = process.platform === 'win32';
const python = win ? 'python' : 'python3';
const git = (...args) => execFileSync('git', args, {encoding:'utf8'}).trim();
const sha = git('rev-parse','HEAD^');
assert.equal(git('diff','--name-only','HEAD^','HEAD'),'tools/bench_sm75.mjs\ntools/verify548.mjs');
assert.equal(sha,'2ff0240d876e798a8cf0a3992b47ec8e0a9fd079','Use the pinned PR checkout');
assert.equal(git('status','--porcelain','--untracked-files=no'),'','Commit or stash tracked edits first');
assert(!extra && (mode === 'dell' && arg && existsSync(arg) || mode === 'l0' && ['sm75','sm86','sm89','sm120'].includes(arg)),
       'Usage: node verify.mjs dell MODEL.gguf | l0 sm75|sm86|sm89|sm120');
const preset = mode === 'dell' ? 'sm75' : arg;
const dir = resolve('build',preset);
mkdirSync(dir,{recursive:true});
const out = mkdtempSync(join(dir,'pr548-'));
const report = {sha,preset,mode,platform:process.platform,checks:{}};
const save = () => writeFileSync(join(out,'results.json'), JSON.stringify(report,null,2));
console.log(out);
const env = {...process.env};
for (const key of Object.keys(env)) if (/^SEPPIA_SM75_/i.test(key)) delete env[key];
function run(name, cmd, args, vars={}) {
    const log = join(out,name+'.log');
    console.log('Starting',name);
    const fd = openSync(log,'w');
    let r;
    try { r = spawnSync(cmd,args,{stdio:['ignore',fd,fd],env:{...env,...vars}}); }
    finally { closeSync(fd); }
    const ok = r.status === 0;
    report.checks[name] = {ok,status:r.status,signal:r.signal,error:r.error?.message};
    save();
    const text = readFileSync(log,'utf8');
    console.log(ok?'PASS':'FAIL',name,r.error?.message || text.trim().slice(ok?-330:-1200));
    if (!ok) process.exitCode=1;
    return ok;
}
function requireRun(...args) { if(!run(...args)) process.exit(1); }
requireRun('gpu','nvidia-smi',['--query-gpu=name,compute_cap,driver_version,memory.total,memory.free','--format=csv']);
const gpu = readFileSync(join(out,'gpu.log'),'utf8').trim().split(/\r?\n/);
assert.equal(gpu.length,2,'Run on a single GPU host');
assert.equal(gpu[1].split(',')[1].trim().replace('.',''),preset.slice(2),'GPU does not match preset');
requireRun('toolkit','nvcc',['--version']);
requireRun('configure','cmake',['--preset',preset,'-DSEPPIA_BUILD_TESTS=ON']);
const compile=['--build',dir,'--parallel','1'];
const exe = x => join(dir,x+(win?'.exe':''));
if(mode==='l0') {
    requireRun('build','cmake',compile);
    run('l0',python,['scripts/premerge_gate.py','--step','ctest-l0','--build',dir]);
    if (/\*\*\*Skipped|Not Run|did not run/i.test(readFileSync(join(out,'l0.log'),'utf8'))) {
        report.checks.l0.ok=false; report.checks.l0.skips=true; process.exitCode=1;
    }
    run('sanitizers',python,['scripts/check_cuda_sanitizers.py',dir,'--full','--json',join(out,'sanitizers.json')]);
    if(!win) {
        run('spills',python,['scripts/check_spills.py',dir,'--strict-hot','--json',join(out,'spills.json')]);
        run('dead',python,['scripts/check_dead_kernels.py','--build',dir]);
    }
} else {
    requireRun('build','cmake',[...compile,'--target','seppia','test_kernels_sm75_kquant','test_kernels_q8_tc_gemm']);
    requireRun('doctor',exe('seppia'),['doctor']);
    for(const t of ['test_kernels_sm75_kquant','test_kernels_q8_tc_gemm']) requireRun(t,exe(t),[]);
    const model=resolve(arg);
    const {librarianPrompt,runLocal}=await import(pathToFileURL(resolve('tools/bench_sm75.mjs')));
    const prompts=join(out,'prompts.json'), ref=join(out,'reference.bin');
    writeFileSync(prompts,JSON.stringify([
        {name:'copy',prompt:librarianPrompt,effort:'none'},
        {name:'capital',prompt:'What is the capital of France? Reply with just the city name.',effort:'none'}
    ]));
    const flags=['validate',model,'--ctx','2048','--prefill-chunk','256','--max-batch','1',
        '--vram-budget','auto','--moe-host-budget','auto','--embed-host','on','--quant','kv=int8',
        '--kv-host-budget','off','--kv-disk','off','--drafter','none','--no-vision','--no-cuda-graphs',
        '--spill-mode'];
    requireRun('reference',exe('seppia'),[...flags,'gpu','--prompts',prompts,'--decode-steps','16','--record-logits',ref],
        {SEPPIA_SM75_MOE_BF16:'1'});
    {
        const name='native', json=join(out,name+'.json');
        const args=[...flags,'gpu','--compare-logits',ref,'--json',json];
        const vars={};
        const ok=run(name,exe('seppia'),args,vars);
        if(existsSync(json)) {
            const {pass,stages,top1_rate,mean_kl,max_kl}=JSON.parse(readFileSync(json,'utf8'));
            const valid=ok && pass===true && stages===34 && [top1_rate,mean_kl,max_kl].every(Number.isFinite)
                && top1_rate>=0.99 && mean_kl<=0.02 && max_kl<=0.15;
            report.checks[name]={...report.checks[name],ok:valid,stages,top1_rate,mean_kl,max_kl};
            if(!valid) process.exitCode=1;
        } else {report.checks[name].ok=false;process.exitCode=1;}
        save();
        if(!win) run('profile',python,['scripts/profile_mem.py','--repeat','2',
            '--max-vram-leak-mb','0','--json',join(out,'memory.json'),'--',exe('seppia'),...args.slice(0,-2)],vars);
    }
    for (const key of Object.keys(process.env)) if (/^SEPPIA_SM75_/i.test(key)) delete process.env[key];
    const monitor = spawn('nvidia-smi',['--query-gpu=timestamp,memory.used,memory.free','--format=csv','-l','1','-f',join(out,'gpu-memory.csv')]);
    monitor.on('error',e=>{report.monitorError=e.message;process.exitCode=1;});
    try {
        await runLocal(exe('seppia'),[...flags.slice(1),'gpu'],out);
        report.checks.copy={ok:true};
    } catch(e) {
        report.checks.copy={ok:false,error:e.message}; process.exitCode=1;
    } finally { if(monitor.pid) monitor.kill(); }
    save();
    for(const tool of ['memcheck','synccheck','racecheck','initcheck'])
        run(tool,'compute-sanitizer',['--tool',tool,'--error-exitcode','91',exe('test_kernels_sm75_kquant')]);
}
report.finished=true;
save();
console.log(JSON.stringify(report,null,2));
