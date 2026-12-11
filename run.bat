@echo off
setlocal
set PYTHON_BIN=python
where python >nul 2>nul
if errorlevel 1 (
    if exist "%LocalAppData%\Programs\Python\Python39\python.exe" (
        set PYTHON_BIN="%LocalAppData%\Programs\Python\Python39\python.exe"
    )
)
if "%1"=="cli" (
    %PYTHON_BIN% -m omniai
) else (
    echo Starting OmniAI Web UI at http://127.0.0.1:8080 ...
    %PYTHON_BIN% -m omniai --web
)
