@echo off
REM Windows equivalent of setup_venv.sh: creates a local virtual environment
REM and installs the project's dependencies into it. Not used on Kaggle --
REM Kaggle notebooks run in their own disposable container and install with
REM plain `pip` instead.
REM
REM Usage (from a Command Prompt, at the repo root or anywhere):
REM   scripts\setup_venv.bat
REM   .venv\Scripts\activate
REM
REM If you use PowerShell instead of cmd.exe, activate with:
REM   .venv\Scripts\Activate.ps1
REM (PowerShell may refuse to run that script the first time -- if so, run
REM  once as yourself, not as admin: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned)

setlocal
cd /d "%~dp0\.."

py -3 -m venv .venv || python -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip -q
pip install -r requirements.txt -q
echo Virtual environment ready at .venv\ -- activate with: .venv\Scripts\activate
endlocal
