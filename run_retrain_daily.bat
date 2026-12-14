@echo off
REM CropGuard Daily Retraining Script
REM Intended to be scheduled via Windows Task Scheduler to run daily at 2 AM

cd /d C:\Users\az\Desktop\CropGuardV2
.venv\Scripts\python.exe -m cropguard.pipelines.retrain_flow --model advanced

REM Log completion
echo Retraining completed at %date% %time% >> logs\retrain_schedule.log
