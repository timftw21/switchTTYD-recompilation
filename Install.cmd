@echo off
rem Builds the tools, checks your game files and keys, unpacks the game into
rem data\local, records the findings and prepares shaders for the installed GPU.
rem
rem Before running:
rem   - put the base game NSP and the 1.0.1 update NSP in "Paper Mario The Thousand Year Door\"
rem   - put prod.keys and title.keys in "Paper Mario The Thousand Year Door\Keys\"
setlocal
cd /d "%~dp0"

call "%~dp0Build.cmd" || goto :failed
"%~dp0build\release\ttyd-tool.exe" selftest >nul || goto :failed
"%~dp0build\release\ttyd-tool.exe" extract >nul || goto :failed
"%~dp0build\release\ttyd-tool.exe" census >nul || goto :failed
"%~dp0build\release\ttyd-tool.exe" shader --translate >nul || goto :failed
"%~dp0build\release\ttyd-tool.exe" shader --prepare >nul || goto :failed

echo.
echo Done. The game and shaders are ready in data\local. The findings are in knowledge.
exit /b 0

:failed
echo.
echo Install stopped. The message above says why; details are in data\local\reports.
exit /b 1
