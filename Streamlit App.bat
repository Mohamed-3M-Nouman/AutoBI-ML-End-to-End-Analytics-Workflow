@echo off

echo Checking if Ollama is running...
tasklist /FI "IMAGENAME eq ollama.exe" 2>NUL | find /I /N "ollama.exe">NUL
if "%ERRORLEVEL%"=="0" (
    echo [OK] Ollama is already running.
) else (
    echo [INFO] Ollama is not running. Starting Ollama in the background...
    start /B ollama serve
    timeout /t 3 /nobreak >NUL
)

echo.
echo Starting Streamlit App...
streamlit run "app_ui.py"

pause