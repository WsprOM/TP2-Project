@echo off
rem One-time setup on a new PC: builds .venv, installs packages, makes the Desktop shortcut.
cd /d "%~dp0"
echo.
echo === Well PdM Dashboard: setup ===
echo.

if exist ".venv\Scripts\python.exe" goto install

where py >nul 2>nul
if %errorlevel%==0 (
    py -3.14 -m venv .venv 2>nul || py -3 -m venv .venv
) else (
    python -m venv .venv
)

if not exist ".venv\Scripts\python.exe" (
    echo Python was not found.
    echo Install Python 3.14 from python.org and tick "Add python.exe to PATH", then run this again.
    pause
    exit /b 1
)

:install
echo Installing packages, this takes a few minutes...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo Package install failed. Check the internet connection and the Python version, then run this again.
    pause
    exit /b 1
)

powershell -NoProfile -Command "$d = $env:SHORTCUT_DIR; if (-not $d) { $d = [Environment]::GetFolderPath('Desktop') }; $r = (Get-Location).Path; $s = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $d 'Well PdM Dashboard.lnk')); $s.TargetPath = Join-Path $r '.venv\Scripts\pythonw.exe'; $s.Arguments = '\"' + (Join-Path $r 'launcher.pyw') + '\"'; $s.WorkingDirectory = $r; $s.IconLocation = Join-Path $r 'app.ico'; $s.Save(); Write-Host ('Shortcut made: ' + (Join-Path $d 'Well PdM Dashboard.lnk'))"

echo.
echo Done. Double-click "Well PdM Dashboard" on the Desktop to open the app.
pause
