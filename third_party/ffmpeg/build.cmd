@echo off
rem Builds FFmpeg 8.1.3 as LGPL 2.1 static libraries (avcodec, avformat, avutil, swresample) for the movie player (DESIGN.txt sections 3 and 9).
rem Usage: third_party\ffmpeg\build.cmd   (no arguments)
rem Input:  data\local\downloads\ffmpeg\ffmpeg-8.1.3.tar.xz   (https://ffmpeg.org/releases/ffmpeg-8.1.3.tar.xz; SHA-256 below, checked before use)
rem Tools:  the msys2 shell and nasm that vcpkg caches (FFMPEG_MSYS2 and FFMPEG_NASM name their folders; the defaults are this machine's vcpkg), the MSVC environment and clang-cl,
rem         lld-link, llvm-lib and llvm-nm from the LLVM that the project's own build uses.
rem Output: data\local\ffmpeg\install\include and \lib (and build.log). Copying them into third_party\ffmpeg\include and \lib is the last step of this script.
rem The extracted tree is untrusted data: nothing in it is run except its own configure and make, at 3 jobs. A fresh tree every time.
setlocal
cd /d "%~dp0..\.." || exit /b 1
set "ROOT=%CD%"
set "TARBALL=%ROOT%\data\local\downloads\ffmpeg\ffmpeg-8.1.3.tar.xz"
set "WORK=%ROOT%\data\local\ffmpeg"
set "EXPECTED=7138d28c96d9d3e3af4ee3d8cad72741f8ffb40da90c1112235dea3ecd3178a3"
if not defined FFMPEG_MSYS2 set "FFMPEG_MSYS2=D:\vcpkg\downloads\tools\msys2\98bfa283738806cc"
if not defined FFMPEG_NASM set "FFMPEG_NASM=D:\vcpkg\downloads\tools\nasm\nasm-2.16.03"

if not exist "%TARBALL%" (
    echo %TARBALL% was not found.
    echo Download https://ffmpeg.org/releases/ffmpeg-8.1.3.tar.xz and save it there.
    exit /b 1
)
if not exist "%FFMPEG_MSYS2%\usr\bin\bash.exe" (
    echo The msys2 shell was not found at %FFMPEG_MSYS2%\usr\bin. Set FFMPEG_MSYS2 to a folder with usr\bin\bash.exe, make.exe, sed.exe, gawk.exe, grep.exe and diff.exe.
    exit /b 1
)
if not exist "%FFMPEG_NASM%\nasm.exe" (
    echo nasm was not found at %FFMPEG_NASM%. Set FFMPEG_NASM to the folder of nasm.exe.
    exit /b 1
)
set "ACTUAL="
for /f "skip=1 delims=" %%h in ('certutil -hashfile "%TARBALL%" SHA256') do if not defined ACTUAL set "ACTUAL=%%h"
set "ACTUAL=%ACTUAL: =%"
if /i not "%ACTUAL%"=="%EXPECTED%" (
    echo The FFmpeg tarball has SHA-256 %ACTUAL%, expected %EXPECTED%.
    exit /b 1
)

if not defined VCToolsInstallDir call :vs_environment || exit /b 1

if exist "%WORK%\src" rmdir /s /q "%WORK%\src" || exit /b 1
mkdir "%WORK%\src" || exit /b 1
tar -xf "%TARBALL%" -C "%WORK%\src" --strip-components=1 || exit /b 1

rem The msys2 tools first (sort, find and the like), then the compilers: lld-link, llvm-lib and clang-cl have no namesake there, and MSVC's link.exe is never named.
set "MSYS2_PATH_TYPE=inherit"
set "PATH=%FFMPEG_MSYS2%\usr\bin;%FFMPEG_NASM%;%PATH%"
"%FFMPEG_MSYS2%\usr\bin\bash.exe" --noprofile --norc "%~dp0build.sh" "%WORK%" > "%WORK%\build.log" 2>&1
if errorlevel 1 (
    echo The FFmpeg build failed; see %WORK%\build.log.
    exit /b 1
)

rem The vendored files: the headers of the four libraries and the four static libraries (avcodec.lib and so on: the msvc toolchain's own names, which CMakeLists.txt links).
set "VENDOR=%~dp0"
if exist "%VENDOR%include" rmdir /s /q "%VENDOR%include" || exit /b 1
if exist "%VENDOR%lib" rmdir /s /q "%VENDOR%lib" || exit /b 1
mkdir "%VENDOR%include" "%VENDOR%lib" || exit /b 1
for %%l in (libavcodec libavformat libavutil libswresample) do xcopy /e /i /q /y "%WORK%\install\include\%%l" "%VENDOR%include\%%l" >nul || exit /b 1
for %%l in (avcodec avformat avutil swresample) do copy /y "%WORK%\install\lib\%%l.lib" "%VENDOR%lib\%%l.lib" >nul || exit /b 1
copy /y "%WORK%\src\COPYING.LGPLv2.1" "%VENDOR%COPYING.LGPLv2.1" >nul || exit /b 1
echo FFmpeg 8.1.3 is built and copied to %VENDOR%.
exit /b 0

:vs_environment
rem clang-cl uses the MSVC runtime libraries and the Windows SDK.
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
rem vcvars looks for vswhere.exe on PATH.
set "PATH=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer;%PATH%"
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
exit /b 0
