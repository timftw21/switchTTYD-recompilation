@echo off
rem Builds the game from your own copy: checks your game files and keys, unpacks the game into
rem data\local, translates its code to C++ and compiles it, and prepares shaders for the installed GPU.
rem
rem Before running:
rem   - put the base game NSP and the 1.0.1 update NSP in "Paper Mario The Thousand Year Door\"
rem   - put prod.keys and title.keys in "Paper Mario The Thousand Year Door\Keys\"
setlocal
cd /d "%~dp0"
set "TOOL=%~dp0build\release\ttyd-tool.exe"

echo [1/7] Building the tools
call "%~dp0Build.cmd" || goto :failed
"%TOOL%" selftest >nul || goto :failed
echo [2/7] Checking and unpacking your game files
"%TOOL%" extract >nul || goto :failed
echo [3/7] Recording what the game contains
"%TOOL%" census >nul || goto :failed
echo [4/7] Translating the game's code to C++
"%TOOL%" recompile --stage all >nul || goto :failed
echo [5/7] Compiling the game (the longest step)
call "%~dp0Build.cmd" || goto :failed
echo [6/7] Translating the game's shaders
"%TOOL%" shader --translate >nul || goto :failed
echo [7/7] Preparing the shaders for your graphics card
"%TOOL%" shader --prepare >nul || goto :failed

echo.
echo Done. Start the game with Play.cmd.
exit /b 0

:failed
echo.
echo Install stopped. The message above says why; details are in data\local\reports.
exit /b 1
