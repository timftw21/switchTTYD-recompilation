@echo off
rem Starts the game. It runs from this folder, where it finds data\local and data\user.
setlocal
cd /d "%~dp0"
if not exist "build\release\ttyd.exe" (
    echo The game is not built yet. Run Install.cmd first.
    exit /b 1
)
"build\release\ttyd.exe" %*
