@echo off
REM Windows: double-click. Sets up the virtual environment (first time only), starts the demo
REM and opens http://localhost:8501 in the browser. Close this window to stop the demo.
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    echo Creating virtual environment .venv ^(first start only, a few minutes^) ...
    python -m venv .venv || goto :error
    .venv\Scripts\python -m pip install --upgrade pip
    .venv\Scripts\python -m pip install -r requirements.txt || goto :error
)
start "" /b cmd /c "timeout /t 6 /nobreak >nul & start http://localhost:8501"
.venv\Scripts\python -m streamlit run app.py
goto :eof
:error
echo Setup failed. Python 3.11 must be installed and on PATH.
pause
