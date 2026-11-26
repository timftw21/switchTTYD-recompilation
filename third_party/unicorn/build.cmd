@echo off
rem Builds Unicorn 2.1.4 (AArch64 only) as a Release shared library, for ttyd-tool's CPU checks (DESIGN.txt section 8).
rem Usage: third_party\unicorn\build.cmd   (no arguments)
rem Input:  data\local\downloads\unicorn-2.1.4.tar.gz   (SHA-256 in third_party\unicorn\VERSION.txt; checked before use)
rem Output: data\local\unicorn\unicorn.dll              (ttyd-tool loads it at run time; ttyd never links or ships it)
rem The extracted tree is untrusted data: nothing in it is run except its own CMake build, at 3 jobs.
setlocal
cd /d "%~dp0..\.." || exit /b 1
set "ROOT=%CD%"
set "TARBALL=%ROOT%\data\local\downloads\unicorn-2.1.4.tar.gz"
set "WORK=%ROOT%\data\local\unicorn"
set "EXPECTED=ea8863f095a0136388694e5a6063afd9bb7650e30243dd6251af59c5ce5601f4"

if not exist "%TARBALL%" (
    echo %TARBALL% was not found.
    echo Download https://github.com/unicorn-engine/unicorn/archive/refs/tags/2.1.4.tar.gz and save it there.
    exit /b 1
)
set "ACTUAL="
for /f "skip=1 delims=" %%h in ('certutil -hashfile "%TARBALL%" SHA256') do if not defined ACTUAL set "ACTUAL=%%h"
set "ACTUAL=%ACTUAL: =%"
if /i not "%ACTUAL%"=="%EXPECTED%" (
    echo The Unicorn tarball has SHA-256 %ACTUAL%, expected %EXPECTED%.
    exit /b 1
)

if not defined VCToolsInstallDir call :vs_environment || exit /b 1

rem A fresh tree every time: the sources and the build folder are rebuilt from the verified tarball.
if exist "%WORK%\src" rmdir /s /q "%WORK%\src" || exit /b 1
if exist "%WORK%\build" rmdir /s /q "%WORK%\build" || exit /b 1
mkdir "%WORK%\src" || exit /b 1
tar -xf "%TARBALL%" -C "%WORK%\src" --strip-components=1 || exit /b 1

cmake -S "%WORK%\src" -B "%WORK%\build" -G Ninja -DCMAKE_BUILD_TYPE=Release ^
    -DCMAKE_C_COMPILER=clang-cl -DCMAKE_LINKER_TYPE=LLD ^
    -DUNICORN_ARCH=aarch64 -DUNICORN_BUILD_TESTS=OFF -DUNICORN_INSTALL=OFF -DUNICORN_LEGACY_STATIC_ARCHIVE=OFF ^
    -DBUILD_SHARED_LIBS=ON || exit /b 1
cmake --build "%WORK%\build" -j 3 || exit /b 1

copy /y "%WORK%\build\unicorn.dll" "%WORK%\unicorn.dll" >nul || exit /b 1
echo Built %WORK%\unicorn.dll
exit /b 0

:vs_environment
rem clang-cl uses the MSVC runtime libraries and the Windows SDK (the same approach as Build.cmd).
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (
    echo Visual Studio with C++ build tools is required: vswhere.exe was not found.
    exit /b 1
)
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR (
    echo Visual Studio C++ build tools were not found.
    exit /b 1
)
set "PATH=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer;%PATH%"
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
exit /b 0
