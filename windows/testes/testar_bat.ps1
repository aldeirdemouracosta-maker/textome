# Testa os .bat do Windows com um docker.exe / curl.exe falsos (rodado no CI, Windows real).
# Cada cenario roda o .bat com o cmd.exe de verdade e confere o codigo de saida e as chamadas.
$ErrorActionPreference = "Stop"
$raiz = Resolve-Path "$PSScriptRoot\..\.."
$bin = Join-Path $env:TEMP "textome_fake_bin"
New-Item -ItemType Directory -Force $bin | Out-Null

$cs = @"
using System; using System.IO; using System.Linq;
public static class Fake {
  static string Dir = Environment.GetEnvironmentVariable("FAKE_STATE");
  static int Env(string k, int d) { var v = Environment.GetEnvironmentVariable(k); return v == null ? d : int.Parse(v); }
  static int Count(string n) { var p = Path.Combine(Dir, n); int c = File.Exists(p) ? int.Parse(File.ReadAllText(p)) : 0; File.WriteAllText(p, (c + 1).ToString()); return c + 1; }
  public static int Main(string[] a) {
    string exe = Path.GetFileNameWithoutExtension(Environment.GetCommandLineArgs()[0]).ToLower();
    string line = exe + " " + string.Join(" ", a);
    File.AppendAllText(Path.Combine(Dir, "calls.log"), line + Environment.NewLine);
    if (exe == "curl") return Count("curl") > Env("FAKE_CURL_FAILS", 2) ? 0 : 7;
    if (a.Length > 0 && a[0] == "info") { if (Env("FAKE_NO_ENGINE", 0) == 1) return 1; return Count("info") > Env("FAKE_INFO_FAILS", 2) ? 0 : 1; }
    if (line.Contains("compose up")) { Console.WriteLine(" Container textome-textome-1  Started"); return Env("FAKE_UP_FAIL", 0); }
    if (line.Contains("ollama list")) {
      if (Count("list") <= Env("FAKE_LIST_FAILS", 1)) return 1;
      Console.WriteLine("NAME   ID   SIZE");
      if (File.Exists(Path.Combine(Dir, "model_pulled"))) Console.WriteLine(Environment.GetEnvironmentVariable("TEXTOME_MODELO") + "  abc  4.7 GB");
      return 0; }
    if (line.Contains("ollama pull")) { File.WriteAllText(Path.Combine(Dir, "model_pulled"), ""); Console.WriteLine("success"); return 0; }
    if (line.Contains("compose stop")) { Console.WriteLine(" Stopped"); return 0; }
    if (line.Contains("compose run")) { Console.WriteLine("Python"); Console.WriteLine("  ok rainette"); return 0; }
    return 0;
  }
}
"@
Add-Type -TypeDefinition $cs -OutputAssembly (Join-Path $bin "docker.exe") -OutputType ConsoleApplication
Copy-Item (Join-Path $bin "docker.exe") (Join-Path $bin "curl.exe") -Force
# A partir daqui, mensagens em stderr dos .bat (ex.: do timeout) nao devem abortar o teste.
$ErrorActionPreference = "Continue"

$falhas = 0
function Cenario($nome, $bat, $esperado, $vars, [string[]]$deveConter, [string[]]$naoDeveConter, [switch]$semDocker) {
  $estado = Join-Path $env:TEMP ("textome_" + [guid]::NewGuid())
  New-Item -ItemType Directory $estado | Out-Null
  $env:FAKE_STATE = $estado
  foreach ($k in "FAKE_INFO_FAILS","FAKE_NO_ENGINE","FAKE_LIST_FAILS","FAKE_CURL_FAILS","FAKE_UP_FAIL") { Remove-Item "env:$k" -ErrorAction SilentlyContinue }
  foreach ($k in $vars.Keys) { Set-Item "env:$k" $vars[$k] }
  if ($vars.ContainsKey("MODELO_JA_BAIXADO")) { New-Item (Join-Path $estado "model_pulled") | Out-Null }
  $pathAntigo = $env:PATH
  if ($semDocker) {
    # O runner tem um docker.exe real em System32: isola so os comandos que o .bat usa.
    $isolado = Join-Path $estado "sistema"
    New-Item -ItemType Directory $isolado | Out-Null
    foreach ($exe in "where.exe","timeout.exe","findstr.exe") { Copy-Item "$env:SystemRoot\System32\$exe" $isolado }
    $env:PATH = $isolado
  } else { $env:PATH = "$bin;$env:SystemRoot\System32;$env:SystemRoot" }
  $saida = & "$env:SystemRoot\System32\cmd.exe" /d /c "call `"$raiz\windows\$bat`" < NUL" 2>&1 | Out-String
  $codigo = $LASTEXITCODE
  $env:PATH = $pathAntigo
  $chamadas = if (Test-Path "$estado\calls.log") { Get-Content "$estado\calls.log" -Raw } else { "" }
  $ok = ($codigo -eq $esperado)
  foreach ($t in $deveConter) { if (-not (($saida + $chamadas).Contains($t))) { $ok = $false; Write-Host "   falta: $t" } }
  foreach ($t in $naoDeveConter) { if (($saida + $chamadas).Contains($t)) { $ok = $false; Write-Host "   nao devia ter: $t" } }
  if ($ok) { Write-Host "OK   $nome (saida $codigo)" } else {
    Write-Host "FALHA $nome (saida $codigo, esperado $esperado)"; Write-Host $saida; Write-Host "--- chamadas:"; Write-Host $chamadas
    $script:falhas++ }
}

Cenario "primeira vez: liga o Docker, baixa o modelo, abre o app" "Iniciar Textome.bat" 0 @{} `
  @("compose up -d", "ollama pull qwen2.5:7b", "Textome pronto", "localhost:8501") @()
Cenario "modelo ja baixado: nao baixa de novo" "Iniciar Textome.bat" 0 @{ MODELO_JA_BAIXADO = "1"; FAKE_INFO_FAILS = "0" } `
  @("Textome pronto") @("ollama pull")
Cenario "Docker nao instalado" "Iniciar Textome.bat" 1 @{} @("nao esta instalado") @("compose up") -semDocker
Cenario "Docker nunca liga" "Iniciar Textome.bat" 1 @{ FAKE_NO_ENGINE = "1" } @("nao respondeu em 3 minutos") @("compose up")
Cenario "falha ao subir os servicos" "Iniciar Textome.bat" 1 @{ FAKE_INFO_FAILS = "0"; FAKE_UP_FAIL = "1" } @("Falha ao iniciar") @("ollama pull")
Cenario "parar" "Parar Textome.bat" 0 @{} @("compose stop", "Textome desligado") @()
Cenario "diagnostico" "Diagnostico Textome.bat" 0 @{ FAKE_INFO_FAILS = "0" } @("python cli.py verificar", "ok rainette", "diagnostico.txt") @()

if ($falhas -gt 0) { Write-Host "$falhas cenario(s) falharam"; exit 1 }
Write-Host "Todos os cenarios passaram."
