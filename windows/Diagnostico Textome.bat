@echo off
rem Mostra o que esta instalado e o que falta. Envie o resultado se pedir ajuda.
setlocal
title Textome - diagnostico
cd /d "%~dp0.."
where docker >nul 2>nul
if errorlevel 1 goto sem_docker
docker info >nul 2>nul
if errorlevel 1 goto docker_desligado
echo  Conferindo o Textome... na primeira vez pode demorar.
echo.
docker compose run --rm textome python cli.py verificar > diagnostico.txt 2>&1
type diagnostico.txt
echo.
echo  Resultado salvo em: %CD%\diagnostico.txt
pause
exit /b 0
:sem_docker
echo  [X] O Docker Desktop nao esta instalado: https://www.docker.com/products/docker-desktop/
pause
exit /b 1
:docker_desligado
echo  [X] O Docker Desktop esta instalado, mas desligado. Abra-o e tente de novo.
pause
exit /b 1
