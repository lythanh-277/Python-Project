@echo off
REM ============================================
REM Hand Landmarks Detection - Batch Script
REM ============================================
chcp 65001 >nul

echo.
echo ========================================
echo 🤖 Hand Landmarks Detection System
echo ========================================
echo.
echo Chọn chế độ chạy:
echo 1. Xem trực tiếp landmarks (test.py)
echo 2. Lấy 21 điểm khung tay (hand_landmarks.py) ⭐ KHUYÊN DÙNG
echo 3. Cài đặt dependencies (install)
echo 4. Thoát
echo.

set /p choice="Nhập lựa chọn (1-4): "

if "%choice%"=="1" (
    echo.
    echo 🎬 Chạy chế độ xem trực tiếp...
    echo.
    C:/Users/ACER/AppData/Local/Programs/Python/Python311/python.exe test.py
) else if "%choice%"=="2" (
    echo.
    echo 📍 Chạy chế độ lấy 21 điểm landmarks...
    echo.
    C:/Users/ACER/AppData/Local/Programs/Python/Python311/python.exe hand_landmarks.py
) else if "%choice%"=="3" (
    echo.
    echo 📦 Cài đặt dependencies...
    echo.
    C:/Users/ACER/AppData/Local/Programs/Python/Python311/python.exe -m pip install -r requirements.txt
    echo.
    echo ✅ Cài đặt xong!
    pause
) else if "%choice%"=="4" (
    echo.
    echo 👋 Tạm biệt!
    exit /b
) else (
    echo.
    echo ❌ Lựa chọn không hợp lệ!
    pause
    goto start
)

pause
