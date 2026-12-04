@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo CARDORA 폰 채점 서비스를 시작합니다...
echo 아래에 표시되는 "휴대폰" 주소를 폰 브라우저에서 여세요. (같은 와이파이)
echo.
python api.py
pause
