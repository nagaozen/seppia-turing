@echo off
setlocal
pushd "%~dp0.." || exit /b 1
set "OUT=build\sm75-probes"
if not exist "%OUT%" mkdir "%OUT%"
if not exist "%OUT%" goto failed
set "FLAGS=-std=c++20 -arch=sm_75 -Isrc -Iinclude -Xptxas=-v"
echo Building Q8 production wrappers
nvcc %FLAGS% -DSEPPIA_PROBE_DISPATCH=1 tools\sm75_q8.cu src\kernels\dense\q8_tc_gemm.cu -o "%OUT%\q8_dispatch.exe"
if errorlevel 1 goto failed
"%OUT%\q8_dispatch.exe"
if errorlevel 1 goto failed
for %%K in (gqa_decode gqa_prefill) do (
    echo Compiling %%K for SM75
    nvcc %FLAGS% -c src\kernels\attn\%%K.cu -o "%OUT%\%%K.obj"
    if errorlevel 1 goto failed
)
echo PASS: Q8 wrappers executed and GQA sources compiled
popd
exit /b 0
:failed
popd
exit /b 1
