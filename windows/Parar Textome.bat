@echo off
rem Desliga o Textome e o Ollama (os dados e o modelo baixado continuam salvos).
setlocal
title Textome - parar
cd /d "%~dp0.."
where docker >nul 2>nul
if errorlevel 1 goto sem_docker
echo  Desligando o Textome...
docker compose stop
if errorlevel 1 goto erro
echo  [ok] Textome desligado.
timeout /t 3 >nul
exit /b 0
:sem_docker
echo  [X] Docker nao encontrado.
pause
exit /b 1
:erro
echo  [X] Nao consegui desligar. O Docker Desktop esta aberto?
pause
exit /b 1
