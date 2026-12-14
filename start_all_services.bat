@echo off
REM Start all services for CropGuard validation

echo ========================================
echo Starting CropGuard Services for Validation
echo ========================================
echo.

echo [1/4] Starting Prefect Server...
start "Prefect Server" cmd /k "cd /d C:\Users\az\Desktop\CropGuardV2 && .venv\Scripts\prefect.exe server start"
timeout /t 3 >nul
echo Prefect UI: http://127.0.0.1:4200
echo.

echo [2/4] Starting MLflow UI...
start "MLflow UI" cmd /k "cd /d C:\Users\az\Desktop\CropGuardV2 && .venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts"
timeout /t 3 >nul
echo MLflow UI: http://localhost:5000
echo.

echo [3/4] Starting Docker Compose (Backend + Frontend)...
docker compose up
echo.
echo Docker Services:
echo   Backend API: http://localhost:8000
echo   Frontend UI: http://localhost:3000
echo.

echo ========================================
echo All services started!
echo ========================================
echo.
echo Services running:
echo   - Prefect UI: http://127.0.0.1:4200
echo   - MLflow UI: http://localhost:5000
echo   - Backend API: http://localhost:8000
echo   - Frontend UI: http://localhost:3000
echo.
echo Press Ctrl+C in Docker window to stop Docker services
echo Close Prefect and MLflow windows to stop those services
