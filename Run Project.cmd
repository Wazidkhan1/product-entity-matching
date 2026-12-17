@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -m product_match %*
  exit /b
)
if exist ".tools\python\python.exe" (
  ".tools\python\python.exe" -m product_match %*
  exit /b
)
echo Install Python and this project using the commands in README.md first.
exit /b 1
