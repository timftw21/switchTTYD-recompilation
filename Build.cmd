@echo off
rem Builds the project with Clang/LLVM, CMake and Ninja.
rem Usage: Build.cmd [windows-release ^| windows-debug]
setlocal
set "PRESET=%~1"
if "%PRESET%"=="" set "PRESET=windows-release"
cd /d "%~dp0"

if not defined VCToolsInstallDir call :vs_environment || exit /b 1
rem The LLVM installer leaves PATH alone: use its default folder when no clang-cl is on PATH (PaperMacheSetup.exe adds it to PATH too).
where clang-cl >nul 2>nul || if exist "%ProgramFiles%\LLVM\bin\clang-cl.exe" set "PATH=%ProgramFiles%\LLVM\bin;%PATH%"

cmake --preset %PRESET% || exit /b 1
cmake --build --preset %PRESET% || exit /b 1
exit /b 0

:vs_environment
rem clang-cl uses the MSVC runtime libraries and the Windows SDK.
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (
    echo Visual Studio with C++ build tools is required: vswhere.exe was not found.
    exit /b 1
)
rem Prefer an install with Visual Studio's CMake and Ninja (PaperMacheSetup.exe may put the Build Tools beside one without them); else any with the C++ tools.
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 Microsoft.VisualStudio.Component.VC.CMake.Project -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR (
    echo Visual Studio C++ build tools were not found.
    exit /b 1
)
rem vcvars looks for vswhere.exe on PATH.
set "PATH=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer;%PATH%"
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
exit /b 0
