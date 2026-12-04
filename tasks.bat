@echo off
setlocal
set PY=venv\Scripts\python.exe
if not exist "%PY%" set PY=python

if "%1"=="" goto help
if "%1"=="run" goto run
if "%1"=="skip-train" goto skip_train
if "%1"=="test" goto test
if "%1"=="lint" goto lint
if "%1"=="dashboard" goto dashboard
if "%1"=="api" goto api
if "%1"=="monitor" goto monitor
goto help

:run
%PY% run_pipeline.py
goto :eof

:skip_train
%PY% run_pipeline.py --skip-train
goto :eof

:test
%PY% -m pytest -q
goto :eof

:lint
%PY% -m ruff check .
%PY% -m black --check src dashboard tests
goto :eof

:dashboard
venv\Scripts\streamlit.exe run dashboard/app.py
goto :eof

:api
venv\Scripts\uvicorn.exe src.api:app --host 0.0.0.0 --port 8000
goto :eof

:monitor
%PY% -m src.monitoring
goto :eof

:help
echo Usage: tasks.bat [run^|skip-train^|test^|lint^|dashboard^|api^|monitor]
