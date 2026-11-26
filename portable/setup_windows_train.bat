@echo off
setlocal
pushd "%~dp0.."

call portable\setup_windows.bat
if errorlevel 1 goto :failed
call .venv\Scripts\activate.bat
python -m pip install -r portable\requirements-train-lock.txt
if errorlevel 1 goto :failed

python -c "import torch; print('torch',torch.__version__,'cuda',torch.cuda.is_available())"
python -m unittest tests.test_sac tests.test_pinn
if errorlevel 1 goto :failed

echo.
echo Training environment ready (CPU torch).
popd
exit /b 0

:failed
echo.
echo Training setup failed. Check the PyTorch CPU index and Python version.
popd
exit /b 1
