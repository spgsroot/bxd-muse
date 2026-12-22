@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
where py.exe >nul 2>nul && (
  py -3 -B -X utf8 benchmarks\dashboard.py %*
  goto done
)
where python.exe >nul 2>nul || (
  echo Python 3.11+ is required. 1>&2
  if "%~1"=="" pause
  exit /b 1
)
python -B -X utf8 benchmarks\dashboard.py %*
:done
set "rc=%errorlevel%"
if not "%rc%"=="0" if "%~1"=="" pause
exit /b %rc%
