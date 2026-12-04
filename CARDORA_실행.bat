@echo off
chcp 65001 >nul
title CARDORA GRADING - AI 카드 분석
cd /d "%~dp0"
echo ================================================
echo   CARDORA GRADING - AI 카드 상태 분석 프로그램
echo ================================================
echo.
echo [1/2] 필수 라이브러리 확인 중...
python -c "import cv2, numpy, PIL" 2>nul
if errorlevel 1 (
    echo   - 라이브러리 설치가 필요합니다. 설치를 진행합니다...
    python -m pip install -r requirements.txt
)
echo [2/2] 프로그램 실행...
echo.
python app.py
if errorlevel 1 pause
