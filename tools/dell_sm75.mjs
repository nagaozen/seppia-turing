// Qwen4 on the Dell G5 5590 (i7-9750H, RTX 2060 6 GiB).
export const dell = Object.freeze({ workers: 6, reserve: 512 });

export function dellProfile(mode, env) {
    if (mode && !['--serve', '--serve-retain', '--serve-fp32', '--plan-only'].includes(mode))
        return null;
    const q8 = mode === '--serve-fp32' ? '0' : (env.SEPPIA_SM75_Q8_K ?? '1');
    if (!['0', '1'].includes(q8)) throw Error('SEPPIA_SM75_Q8_K must be 0 or 1');
    return {
        SEPPIA_SM75_Q8_K: q8,
        SEPPIA_SM75_WORKERS: env.SEPPIA_SM75_WORKERS || String(dell.workers),
        SEPPIA_SM75_RETAIN_CACHE: '1',
        SEPPIA_SM75_GPU_PREFILL: '1',
        SEPPIA_SM75_OVERLAP: '0'
    };
}
