
@echo off
setlocal EnableExtensions
title NONG TRI AI - KHOI DONG HE THONG

REM ==========================================================
REM NONG TRI AI
REM Dat file nay tai thu muc goc:
REM AI_PLANT_DOCTOR_PACKAGE\start.bat
REM ==========================================================

cd /d "%~dp0"

set "ROOT=%~dp0"
set "BACKEND=%ROOT%backend"
set "FRONTEND=%ROOT%frontend"
set "PYTHON=%BACKEND%\venv\Scripts\python.exe"
set "API_URL=http://127.0.0.1:8000/api/health"
set "WEB_URL=http://127.0.0.1:8000"

echo.
echo ================================================
echo                 NONG TRI AI
echo          KHOI DONG HE THONG
echo ================================================
echo.

REM Kiem tra Python
if not exist "%PYTHON%" (
    echo [LOI] Khong tim thay Python trong moi truong ao:
    echo "%PYTHON%"
    pause
    exit /b 1
)

REM Kiem tra Backend
if not exist "%BACKEND%\app\main.py" (
    echo [LOI] Khong tim thay backend\app\main.py
    pause
    exit /b 1
)

REM Kiem tra giao dien
if not exist "%FRONTEND%\index.html" (
    echo [LOI] Khong tim thay frontend\index.html
    pause
    exit /b 1
)

echo [1/2] Kiem tra Backend...

powershell -NoProfile -ExecutionPolicy Bypass -Command ^
 "try { $r = Invoke-WebRequest -Uri '%API_URL%' -TimeoutSec 2; if ($r.StatusCode -eq 200) { exit 0 } else { exit 1 } } catch { exit 1 }"

if errorlevel 1 (
    echo Backend chua chay. Dang khoi dong FastAPI...

    start "Nong Tri AI - Backend" cmd /k "cd /d ""%BACKEND%"" && ""%PYTHON%"" -m uvicorn app.main:app --host 0.0.0.0 --port 8000"
) else (
    echo Backend da chay san, khong khoi dong them.
)

echo.
echo [2/2] Cho Backend san sang...

set "READY=0"

for /L %%i in (1,1,60) do (
    powershell -NoProfile -ExecutionPolicy Bypass -Command ^
     "try { $r = Invoke-WebRequest -Uri '%API_URL%' -TimeoutSec 2; if ($r.StatusCode -eq 200) { exit 0 } else { exit 1 } } catch { exit 1 }" >nul 2>&1

    if not errorlevel 1 (
        set "READY=1"
        goto :backend_ready
    )

    timeout /t 2 /nobreak >nul
)

:backend_ready

if "%READY%"=="0" (
    echo [CANH BAO] Backend chua phan hoi sau 120 giay.
    echo Hay kiem tra cua so Backend de xem loi.
) else (
    echo Backend da san sang!
)

echo.
echo ================================================
echo Website:  %WEB_URL%
echo API Docs: %WEB_URL%/docs
echo API Health: %API_URL%
echo ================================================
echo.

if "%READY%"=="1" (
    echo Dang mo website...
    timeout /t 2 /nobreak >nul
    start "" "%WEB_URL%"
) else (
    echo Backend chua san sang, khong tu dong mo website.
)

echo.
echo LUU Y:
echo - Chi can mot Backend tren cong 8000.
echo - Khong can Live Server cong 5500.
echo - Ngrok su dung tunnel cong 8000.
echo.
pause
endlocal
