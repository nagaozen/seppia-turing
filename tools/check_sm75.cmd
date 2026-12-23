@echo off
setlocal
pushd "%~dp0.." || exit /b 1
set "OUT=build\sm75-probes"
if not exist "%OUT%" mkdir "%OUT%"
if not exist "%OUT%" goto failed
set "FLAGS=-std=c++20 -arch=sm_75 -Isrc -Iinclude -Xptxas=-v"
if /i "%~1"=="iq4" goto iq4
if /i "%~1"=="moe" goto moe
echo Building Q8 production wrappers
nvcc %FLAGS% -DSEPPIA_PROBE_DISPATCH=1 tools\sm75_q8.cu src\kernels\dense\q8_tc_gemm.cu -o "%OUT%\q8_dispatch.exe"
if errorlevel 1 goto failed
"%OUT%\q8_dispatch.exe"
if errorlevel 1 goto failed
echo Checking SM75 E4M3 conversion
nvcc %FLAGS% tools\sm75_fp8.cu -o "%OUT%\fp8.exe"
if errorlevel 1 goto failed
"%OUT%\fp8.exe"
if errorlevel 1 goto failed
for %%K in (gqa_decode gqa_prefill) do (
    echo Compiling %%K for SM75
    nvcc %FLAGS% -c src\kernels\attn\%%K.cu -o "%OUT%\%%K.obj"
    if errorlevel 1 goto failed
)
echo Testing dense BF16 GQA prefill against CPU attention
nvcc %FLAGS% tools\sm75_gqa.cu "%OUT%\gqa_prefill.obj" -o "%OUT%\gqa.exe"
if errorlevel 1 goto failed
"%OUT%\gqa.exe"
if errorlevel 1 goto failed
echo PASS: Q8, FP8 and BF16 prefill executed, GQA decode compiled
:moe
echo Testing MoE routing and mapped host memory
nvcc %FLAGS% tools\sm75_moe.cu src\kernels\moe\route.cu src\kernels\moe\cache.cu -o "%OUT%\moe.exe"
if errorlevel 1 goto failed
"%OUT%\moe.exe"
if errorlevel 1 goto failed
for %%K in (iq_dp4a spill_ring) do (
    echo Compiling %%K for SM75
    nvcc %FLAGS% -c src\kernels\moe\%%K.cu -o "%OUT%\%%K.obj"
    if errorlevel 1 goto failed
)
echo PASS: MoE routing and cache executed, IQ DP4A and spill ring compiled
:iq4
echo Testing IQ4_XS expert projections for one token
nvcc %FLAGS% tools\sm75_iq4.cu src\kernels\moe\up_kquant.cu src\kernels\moe\down_kquant.cu -o "%OUT%\iq4.exe"
if errorlevel 1 goto failed
"%OUT%\iq4.exe"
if errorlevel 1 goto failed
popd
exit /b 0
:failed
popd
exit /b 1
