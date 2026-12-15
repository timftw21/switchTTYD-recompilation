@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"
set "CONFIG=release"
set "FILTER="
if "%~1"=="--restart" goto :restart
set "SETTINGS=%~dp0data\user\settings.json"
if not "%~1"=="" set "SETTINGS=%~f1"
goto :build

:restart
set "SETTINGS=%TTYD_MOD_SETTINGS%"
set "FILTER=--enabled-only"
if /i "%TTYD_MOD_CONFIG%"=="debug" set "CONFIG=debug"
call :build >"data\local\reports\mod-build.log" 2>&1
exit /b %errorlevel%

:build
if not exist "%SETTINGS%" (
    echo Add your mod folders in Settings under Mods, then close the game.
    goto :failed
)
echo Preparing native code for the mod folders in Settings...
"%~dp0build\%CONFIG%\ttyd-tool.exe" recompile --stage all --mod-settings "%SETTINGS%" %FILTER% >nul || goto :failed
call "%~dp0Build.cmd" windows-%CONFIG% || goto :failed
echo Done. Start the game and enable your mods in Settings.
exit /b 0

:failed
echo Could not build mods. Check the mod folders and data\local\reports\recompile.json.
if not defined FILTER if "%~1"=="" pause
exit /b 1
