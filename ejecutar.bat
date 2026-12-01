@echo off
rem Ejecuta la demo (src\demo.py) desde la carpeta del repositorio, con el
rem entorno .venv si existe.
title Deteccion de crisis epilepticas en EEG
cd /d "%~dp0"
set PYTHON=python
if exist .venv\Scripts\python.exe set PYTHON=.venv\Scripts\python.exe
%PYTHON% src\demo.py
