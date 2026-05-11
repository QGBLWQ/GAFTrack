@echo off
chcp 65001 >nul
cd /d "%~dp0.."

echo ========================================
echo   GAFTrack Demo - Client Launcher
echo ========================================
echo.
echo [1/3] Connecting SSH tunnel...
start "GAFTrack-SSH-Tunnel" /MIN ssh -N -L 8010:127.0.0.1:8010 -p 32505 root@connect.westc.seetacloud.com

echo [2/3] Waiting for tunnel to establish...
timeout /t 3 /nobreak >nul

echo [3/3] Starting demo client...
echo.

python demo/demo_app.py --config demo/config/client.yaml

echo.
echo Demo client closed. Press Ctrl+C in the SSH tunnel window to close it.
pause
