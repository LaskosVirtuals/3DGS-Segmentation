@echo off
rem Start the pipeline UI on http://127.0.0.1:8780/ (local only) and open it in the browser.
rem The window stays open while the app runs; closing it stops the app.
cd /d "%~dp0.."
if not exist ".venv\Scripts\python.exe" goto not_installed
".venv\Scripts\python.exe" app\server.py %*
if errorlevel 1 goto failed
exit /b 0

:not_installed
echo The app is not installed in this folder yet:
echo %CD%
echo.
echo Run install.bat in this folder first (double-click it), then start.bat again.
echo Every extracted copy of the ZIP has its own installation: if you installed it in another
echo folder, start the app from that folder's app\start.bat.
pause
exit /b 1

:failed
echo.
echo The app stopped with an error (see the messages above).
pause
exit /b 1
