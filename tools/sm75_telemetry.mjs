import { spawn } from 'node:child_process';
import { appendFileSync } from 'node:fs';
import { createInterface } from 'node:readline';
import { join } from 'node:path';

// Keep both probes alive across requests. LibreHardwareMonitor is optional.
const windows = String.raw`
$ErrorActionPreference = 'SilentlyContinue'
$lhm = Get-CimClass -Namespace root\LibreHardwareMonitor -ClassName Sensor
while ($true) {
  $cpu = Get-CimInstance Win32_PerfFormattedData_Counters_ProcessorInformation -Filter "Name='_Total'"
  $mem = Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory
  $gpu = Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory
  $video = Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUEngine -Filter "Name LIKE '%VideoDecode%'"
  $sensors = $null
  if ($lhm) {
    $sensors = Get-CimInstance -Namespace root\LibreHardwareMonitor -ClassName Sensor -Filter "Name='CPU Package'"
  }
  [ordered]@{
    cpuMHz=$cpu.ProcessorFrequency
    cpuPerfPct=$cpu.PercentProcessorPerformance
    cpuBusyPct=$cpu.PercentProcessorTime
    cpuC=($sensors | Where-Object SensorType -eq Temperature | Measure-Object Value -Maximum).Maximum
    cpuW=($sensors | Where-Object SensorType -eq Power | Measure-Object Value -Maximum).Maximum
    availableMiB=$mem.AvailableMBytes
    pageReadsSec=$mem.PageReadsPersec
    dedicatedBytes=($gpu | Measure-Object DedicatedUsage -Sum).Sum
    sharedBytes=($gpu | Measure-Object SharedUsage -Sum).Sum
    videoDecodePct=($video | Measure-Object UtilizationPercentage -Maximum).Maximum
  } | ConvertTo-Json -Compress
  Start-Sleep -Milliseconds 1500
}`;

const keys = ['gpuMHz','vramMHz','gpuC','gpuW','gpuBusyPct','memoryBusyPct','usedMiB','freeMiB'];
export function parseGpu(line) {
    const values = line.split(',').map(x => x.trim());
    if (values.length !== keys.length) throw Error(line);
    return Object.fromEntries(keys.map((k,i) => [k, values[i] && Number.isFinite(+values[i]) ? +values[i] : null]));
}

export function monitor(dir) {
    const file = join(dir, 'telemetry.jsonl');
    const children = [];
    function probe(source, exe, args, parse) {
        const child = spawn(exe, args, {windowsHide:true, stdio:['ignore','pipe','pipe']});
        children.push(child);
        const save = data => appendFileSync(file, JSON.stringify({ms:Date.now(), source, ...data}) + '\n');
        child.on('error', e => save({error:e.message}));
        child.stderr.on('data', d => save({error:String(d).slice(0,300)}));
        createInterface({input:child.stdout}).on('line', line => {
            let data;
            try { data = parse(line); } catch { data = {error:line.slice(0,300)}; }
            save(data);
        });
    }
    probe('gpu','nvidia-smi',['-i','0','--query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu,utilization.memory,memory.used,memory.free',
        '--format=csv,noheader,nounits','-l','1'],parseGpu);
    if (process.platform === 'win32')
        probe('host','powershell.exe',['-NoProfile','-NonInteractive','-Command',windows],JSON.parse);
    const stop = () => {
        for (const child of children) if (child.pid && child.exitCode === null) child.kill();
        process.off('exit',stop);
    };
    process.once('exit',stop);
    return stop;
}
