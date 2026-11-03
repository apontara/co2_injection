@echo off
REM Abre a interface grafica do ROM no navegador (duplo clique neste arquivo).
cd /d "%~dp0"
".venv\Scripts\python.exe" -m streamlit run interface_rom.py
pause
