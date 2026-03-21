@echo off
chcp 65001 >nul
echo ==========================================
echo      BERT 新闻分类项目一键启动脚本
echo ==========================================

echo [1/2] 正在启动后端服务 (Python API)...
:: 使用 start 命令打开新窗口运行后端
:: 尝试激活 yolo_v5 环境
start "BERT Backend API" cmd /k "call conda activate yolo_v5 && python 04-bert\src\api.py"

echo [2/2] 正在启动前端服务 (Vue)...
cd 08-frontend

:: 检查是否需要安装依赖
IF NOT EXIST "node_modules" (
    echo 检测到初次运行，正在安装前端依赖 (npm install)...
    call npm install
)

:: 启动前端
start "Vue Frontend" cmd /k "npm run dev"

echo.
echo 正在等待服务启动，5秒后自动打开浏览器...
timeout /t 5 >nul
start http://localhost:5173

echo.
echo ==========================================
echo 启动指令已发送！
echo 后端地址: http://localhost:8004
echo 前端地址: http://localhost:5173 (请查看前端窗口确认)
echo ==========================================
echo.
pause
