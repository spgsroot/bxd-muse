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
  if not defined BXD_RAM_KV_MIB set "BXD_RAM_KV_MIB=4096"
  if not defined BXD_KV_TAIL set "BXD_KV_TAIL=1"
  if not defined BXD_NGRAM_INDEX set "BXD_NGRAM_INDEX=1"
  if not defined BXD_BPE_CACHE set "BXD_BPE_CACHE=1"
)
for %%M in (384 512 640) do if "%BXD_WDDM_MARGIN%"=="%%M" set "MARGIN=%%M"
echo Local BXD - %CTX% tokens - http://127.0.0.1:8080/health - Ctrl+C to stop
"%BXD_EXE%" serve --model "%TARGET%" --drafter "%DRAFT%" --spec-m 16 --ctx %CTX% --kv-q8 --no-relax --host 127.0.0.1 --port 8080 --model-id muse-glimmer-uncensored --vram-margin-mb %MARGIN%
exit /b %errorlevel%
