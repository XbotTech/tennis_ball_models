@echo off
rem ============================================================================
rem Generic WASB training launcher. Pure ASCII only.
rem
rem Usage:
rem   scripts\train_wasb.bat <config-name>
rem
rem Example:
rem   scripts\train_wasb.bat wasb_finetune_v5
rem   scripts\train_wasb.bat wasb_finetune_v5_temporal
rem
rem Convention: config path = configs\tennis\<config-name>.yaml and
rem run dir = runs\tennis\<config-name> (config output.name should equal it).
rem
rem Auto-resume: if <run>\last.pt exists it is used; move last.pt away to
rem retrain from scratch.
rem
rem Schedule it (task name must be ball_detect_train_<config-name> so the
rem script can delete the task when training ends):
rem   schtasks /Create /TN ball_detect_train_wasb_finetune_v5 ^
rem     /TR "C:\work\ball_detect\scripts\train_wasb.bat wasb_finetune_v5" ^
rem     /SC ONCE /ST 23:59 /F
rem   powershell -Command "$s=(Get-ScheduledTask -TaskName 'ball_detect_train_wasb_finetune_v5').Settings; $s.StopIfGoingOnBatteries=$false; $s.DisallowStartIfOnBatteries=$false; Set-ScheduledTask -TaskName 'ball_detect_train_wasb_finetune_v5' -Settings $s"
rem   schtasks /Run /TN ball_detect_train_wasb_finetune_v5
rem ============================================================================
setlocal
cd /d "%~dp0.."

set "STAGE=%~1"
if "%STAGE%"=="" (
  echo Usage: %~nx0 ^<config-name^>
  echo Example: %~nx0 wasb_finetune_v5
  exit /b 1
)
set "CONFIG=configs\tennis\%STAGE%.yaml"
if not exist "%CONFIG%" (
  echo [Error] config not found: %CONFIG%
  exit /b 1
)

set "RUNDIR=runs\tennis\%STAGE%"
set "LOG=%RUNDIR%\stdout.log"
set "TASK=ball_detect_train_%STAGE%"
if not exist "%RUNDIR%" mkdir "%RUNDIR%"

set "PYTHONUNBUFFERED=1"
set "PYTHONIOENCODING=utf-8"

set "RESUME="
if exist "%RUNDIR%\last.pt" set "RESUME=--resume %RUNDIR%\last.pt"

echo [%date% %time%] %STAGE% start  mode=%RESUME% >> "%LOG%"
".venv\Scripts\python.exe" -m ball_detect.engine.train_wasb --config "%CONFIG%" %RESUME% >> "%LOG%" 2>&1
echo [%date% %time%] %STAGE% DONE (exit=%ERRORLEVEL%) >> "%LOG%"

schtasks /Delete /TN "%TASK%" /F >nul 2>&1
echo [%date% %time%] deleted scheduled task %TASK% >> "%LOG%"
