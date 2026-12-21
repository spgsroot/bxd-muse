@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
where cl.exe >nul 2>nul || (
  echo Start this script from an x64 Native Tools Command Prompt for VS 2022. 1>&2
  exit /b 1
)
where nvcc.exe >nul 2>nul || exit /b 1
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBXD_CUDA=ON -DBXD_CUDA_ARCH=120a-real || exit /b 1
cmake --build build --target bxd bxd-host-tests -j 3 || exit /b 1
ctest --test-dir build --output-on-failure
exit /b %errorlevel%
