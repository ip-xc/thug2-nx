@echo off
rem Builds xbe_symbols and xbe_recomp into build-tools\.
setlocal
call "%~dp0vsenv.cmd" || exit /b 1
cd /d "%~dp0.."
cmake -S tools\recomp_tools -B build-tools -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ || exit /b 1
if "%JOBS%"=="" set JOBS=12
ninja -C build-tools -j%JOBS% xbe_symbols xbe_recomp || exit /b 1
echo Built build-tools\xbe_symbols.exe and build-tools\xbe_recomp.exe
