@echo off
rem Doble clic para abrir la interfaz del reconocedor en el navegador.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Preparando Python por primera vez. Esto necesita internet solo una vez...
  py -3.12 -m venv .venv 2>nul || py -3 -m venv .venv 2>nul || python -m venv .venv
  if not exist ".venv\Scripts\python.exe" (
    echo No se encontro Python. Instala Python 3.12 de 64 bits desde python.org y abre este archivo otra vez.
    pause
    exit /b 1
  )
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 (
    echo La instalacion de paquetes fallo. Revisa la conexion a internet y vuelve a intentar.
    rmdir /s /q .venv
    pause
    exit /b 1
  )
)
".venv\Scripts\python.exe" interfaz.py
pause
