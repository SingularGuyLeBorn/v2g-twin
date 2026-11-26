@echo off
setlocal
pushd "%~dp0.."

if not exist ".venv\Scripts\python.exe" (
  where py >nul 2>nul
  if errorlevel 0 (
    py -3.8 -m venv .venv
    if errorlevel 1 py -3 -m venv .venv
  ) else (
    python -m venv .venv
  )
)
if not exist ".venv\Scripts\python.exe" goto :failed

call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r portable\requirements-runtime-lock.txt
if errorlevel 1 goto :failed

python -c "import sys,numpy,matplotlib; print(sys.version); print('numpy',numpy.__version__,'matplotlib',matplotlib.__version__)"
python -m unittest discover -s tests
if errorlevel 1 goto :failed

echo.
echo Runtime environment ready. Run portable\run_windows.bat
popd
exit /b 0

:failed
echo.
echo Setup failed. Check Python 3.8/3.10 and network access.
popd
exit /b 1
