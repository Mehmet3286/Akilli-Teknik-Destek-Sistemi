@echo off
setlocal
cd /d "%~dp0"

echo Akilli Teknik Destek Sistemi baslatiliyor...

curl.exe -sS --max-time 2 http://127.0.0.1:8000/api/health >nul 2>&1
if not errorlevel 1 (
    echo Uygulama zaten 8000 portunda calisiyor.
    start "" "http://127.0.0.1:8000/"
    exit /b 0
)

if not exist ".venv\Scripts\python.exe" (
    echo Sanal ortam olusturuluyor...
    py -3 -m venv .venv
    if errorlevel 1 (
        echo HATA: Python sanal ortami olusturulamadi.
        echo Python 3.11 veya yeni surumu yukleyip tekrar deneyin.
        pause
        exit /b 1
    )
)

".venv\Scripts\python.exe" -m pip install -r requirements.txt --disable-pip-version-check
if errorlevel 1 (
    echo HATA: Gerekli Python paketleri yuklenemedi.
    pause
    exit /b 1
)

start "" "http://127.0.0.1:8000/"
".venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
if errorlevel 1 (
    echo.
    echo HATA: Uygulama baslatilamadi.
    pause
)
