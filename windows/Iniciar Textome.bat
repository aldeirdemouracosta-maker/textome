@echo off
rem ============================================================
rem  Textome - inicia o aplicativo com dois cliques (Windows)
rem  Requer: Docker Desktop (https://www.docker.com/products/docker-desktop/)
rem ============================================================
setlocal
title Textome

rem Modelo de IA. Em PC com 8 GB de RAM ou menos, troque por: qwen2.5:3b
set "TEXTOME_MODELO=qwen2.5:7b"

rem Vai para a pasta do Textome (a pasta acima desta)
cd /d "%~dp0.."
if not exist "docker-compose.yml" goto sem_pasta

echo.
echo  ==========================================
echo    TEXTOME - iniciando
echo  ==========================================
echo.

rem --- 1. Docker instalado? ---
where docker >nul 2>nul
if errorlevel 1 goto sem_docker

rem --- 2. Docker ligado? Se nao, abre o Docker Desktop e espera ---
docker info >nul 2>nul
if not errorlevel 1 goto docker_ok
echo  Abrindo o Docker Desktop...
if exist "%ProgramFiles%\Docker\Docker\Docker Desktop.exe" start "" "%ProgramFiles%\Docker\Docker\Docker Desktop.exe"
echo  Aguardando o Docker ficar pronto - pode levar 1 a 2 minutos...
set /a TENTATIVAS=0
:espera_docker
timeout /t 5 /nobreak >nul
docker info >nul 2>nul
if not errorlevel 1 goto docker_ok
set /a TENTATIVAS+=1
if %TENTATIVAS% geq 36 goto docker_nao_respondeu
goto espera_docker

:docker_ok
echo  [ok] Docker ligado.

rem --- 3. Sobe o Textome e o Ollama ---
if not exist "dados" mkdir "dados"
echo.
echo  Iniciando o Textome. Na PRIMEIRA vez a preparacao leva de 10 a 20 minutos;
echo  depois, poucos segundos.
echo.
docker compose up -d
if errorlevel 1 goto erro_compose

rem --- 4. Modelo de IA baixado? ---
set /a TENTATIVAS=0
:espera_ollama
docker compose exec -T ollama ollama list >nul 2>nul
if not errorlevel 1 goto ollama_ok
set /a TENTATIVAS+=1
if %TENTATIVAS% geq 30 goto erro_ollama
timeout /t 2 /nobreak >nul
goto espera_ollama

:ollama_ok
docker compose exec -T ollama ollama list | findstr /i /c:"%TEXTOME_MODELO%" >nul
if not errorlevel 1 goto modelo_ok
echo.
echo  Baixando o modelo de IA %TEXTOME_MODELO% - cerca de 2 a 5 GB, so na primeira vez...
docker compose exec -T ollama ollama pull %TEXTOME_MODELO%
if errorlevel 1 goto erro_modelo
:modelo_ok
echo  [ok] Modelo de IA %TEXTOME_MODELO% pronto.

rem --- 5. Espera o app responder e abre o navegador ---
set /a TENTATIVAS=0
:espera_app
curl -s -o nul http://localhost:8501/_stcore/health >nul 2>nul
if not errorlevel 1 goto app_ok
set /a TENTATIVAS+=1
if %TENTATIVAS% geq 90 goto erro_app
timeout /t 2 /nobreak >nul
goto espera_app

:app_ok
echo.
echo  ==========================================
echo    Textome pronto:  http://localhost:8501
echo  ==========================================
echo.
echo  Coloque seus arquivos na pasta "dados" do Textome.
echo  Para desligar: clique duas vezes em "Parar Textome.bat".
echo.
start "" "http://localhost:8501"
pause
exit /b 0

rem ------------------------- erros -------------------------
:sem_pasta
echo.
echo  [X] Nao encontrei o docker-compose.yml.
echo      Deixe este arquivo dentro da pasta "windows" do Textome.
goto fim_erro

:sem_docker
echo.
echo  [X] O Docker Desktop nao esta instalado.
echo      1. Instale o Docker Desktop - a pagina vai abrir agora.
echo      2. Reinicie o computador.
echo      3. Clique de novo em "Iniciar Textome.bat".
start "" "https://www.docker.com/products/docker-desktop/"
goto fim_erro

:docker_nao_respondeu
echo.
echo  [X] O Docker nao respondeu em 3 minutos.
echo      Abra o Docker Desktop manualmente, espere aparecer "Engine running"
echo      e clique de novo em "Iniciar Textome.bat".
goto fim_erro

:erro_compose
echo.
echo  [X] Falha ao iniciar o Textome. Veja a mensagem acima.
echo      Dica: rode "Diagnostico Textome.bat" e envie o resultado.
goto fim_erro

:erro_ollama
echo.
echo  [X] O servico de IA - Ollama - nao respondeu.
echo      Rode "Diagnostico Textome.bat" e envie o resultado.
goto fim_erro

:erro_modelo
echo.
echo  [X] Nao foi possivel baixar o modelo %TEXTOME_MODELO%.
echo      Confira a internet. Sem o modelo, use o "Modo mock" no aplicativo.
goto fim_erro

:erro_app
echo.
echo  [X] O aplicativo nao respondeu em 3 minutos.
echo      Veja os registros com:  docker compose logs textome
goto fim_erro

:fim_erro
echo.
pause
exit /b 1
