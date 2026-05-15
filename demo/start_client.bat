@echo off
chcp 65001 >nul
cd /d "%~dp0.."

echo ========================================
echo   GAFTrack Demo - One-Click Launcher
echo ========================================
echo.
echo [1/4] Starting server on remote host...
ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 -p 32505 root@connect.westc.seetacloud.com "fuser -k 8010/tcp 2>/dev/null; sleep 1; cd /root/autodl-tmp/mplt_baseline/MPLT && nohup /root/miniconda3/bin/python3.8 demo/demo_server.py --config demo/config/server.yaml > /tmp/demo_server.log 2>&1 &" 2>nul
echo        Server launch command sent.

echo [2/4] Connecting SSH tunnel...
start "GAFTrack-SSH-Tunnel" /MIN ssh -N -L 8010:127.0.0.1:8010 -p 32505 root@connect.westc.seetacloud.com

echo [3/4] Waiting for server to be ready...
timeout /t 8 /nobreak >nul

echo [4/4] Starting demo client...
echo.

python demo/demo_app.py --config demo/config/client.yaml

echo.
echo Demo client closed. Press Ctrl+C in the SSH tunnel window to close it.
pause
