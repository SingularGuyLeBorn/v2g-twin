@echo off
setlocal
pushd "%~dp0.."
if not exist ".venv\Scripts\python.exe" (
  echo Please run portable\setup_windows.bat first.
  popd
  exit /b 1
)
call .venv\Scripts\activate.bat
python -m v2g --policy rule --seed 0 --out results
popd
