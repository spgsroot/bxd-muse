@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
set "BXD_EXE=%~dp0bxd-muse.exe"
if not exist "%BXD_EXE%" set "BXD_EXE=%~dp0build\bxd.exe"
if not exist "%BXD_EXE%" (
  echo No engine. Extract the Windows release or run build-windows.cmd first. 1>&2
  exit /b 1
)
if not defined MUSE_MODELS set "MUSE_MODELS=%~dp0models"
set "TARGET=%MUSE_MODELS%\muse_glimmer_1_5_30b_uncensored_blackwell_win16g.gguf"
set "DRAFT=%MUSE_MODELS%\muse_glimmer_1_5_30b_dflash2_vtq_t3.gguf"
for %%F in ("%TARGET%" "%DRAFT%") do if not exist "%%~F" (
  echo Missing model: "%%~F". See README.md. 1>&2
  exit /b 1
)
set "CTX=260000"
if not "%~1"=="" (
  set "CTX="
  for %%C in (120000 130000 131072 200000 224000 260000) do if "%~1"=="%%C" set "CTX=%%C"
)
if not defined CTX (
  echo Choose 120000, 130000, 131072, 200000, 224000 or 260000. 1>&2
  exit /b 1
)
set "MARGIN=384"
if not defined BXD_MAX_BATCH set "BXD_MAX_BATCH=1024"
if "%CTX%"=="260000" (
  set "MARGIN=512"
  if not defined BXD_RAM_KV_MIB set "BXD_RAM_KV_MIB=16384"
  if not defined BXD_KV_TAIL set "BXD_KV_TAIL=1"
  if not defined BXD_NGRAM_INDEX set "BXD_NGRAM_INDEX=1"
  if not defined BXD_BPE_CACHE set "BXD_BPE_CACHE=1"
  if not defined BXD_TOKEN_PREFIX set "BXD_TOKEN_PREFIX=1"
  if not defined BXD_INCREMENTAL_KV set "BXD_INCREMENTAL_KV=1"
  if not defined BXD_Q8_ONE_EXP set "BXD_Q8_ONE_EXP=1"
  if not defined BXD_DMA_AHEAD set "BXD_DMA_AHEAD=1"
  if not defined BXD_DYNAMIC_FFN set "BXD_DYNAMIC_FFN=1"
  if not defined BXD_KV_SCATTER set "BXD_KV_SCATTER=1"
  rem The 16 GB preset is specific to one free RTX 5070 Ti; don't cap larger GPUs.
  for /f "tokens=1,2 delims=, " %%A in ('nvidia-smi -i 0 --query-gpu^=memory.total^,memory.free --format^=csv^,noheader^,nounits 2^>nul') do if %%A LEQ 16384 if %%B GEQ 15360 (
    if not defined BXD_PREFILL_BATCH set "BXD_PREFILL_BATCH=1024"
    if not defined BXD_KV_BALANCE set "BXD_KV_BALANCE=1"
    if not defined BXD_PLAN_MIB set "BXD_PLAN_MIB=14653"
    set "MARGIN=384"
  )
  if not defined BXD_PREFILL_BATCH set "BXD_PREFILL_BATCH=512"
)
for %%M in (384 448 512 640) do if "%BXD_WDDM_MARGIN%"=="%%M" set "MARGIN=%%M"
echo Local BXD - %CTX% tokens - http://127.0.0.1:8080/health - Ctrl+C to stop
"%BXD_EXE%" serve --model "%TARGET%" --drafter "%DRAFT%" --spec-m 16 --ctx %CTX% --kv-q8 --no-relax --host 127.0.0.1 --port 8080 --model-id muse-glimmer-uncensored --vram-margin-mb %MARGIN%
exit /b %errorlevel%
