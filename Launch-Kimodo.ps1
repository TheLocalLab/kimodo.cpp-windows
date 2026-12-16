#Requires -Version 5.1
<#
.SYNOPSIS
  Local launcher for kimodo.cpp - generate motion or start the demo web UI.

.DESCRIPTION
  Double-click via Launch-Kimodo.bat, or run from PowerShell:
    powershell -ExecutionPolicy Bypass -File Launch-Kimodo.ps1 -Prompt "a person waving" -Frames 120 -Steps 50 -Seed 42
    powershell -ExecutionPolicy Bypass -File Launch-Kimodo.ps1 -Mode demo

  Tested on: VS Community 2026, Vulkan SDK 1.4.357.0, Go 1.27.1, Python 3.10 + huggingface_hub.

  Text encoder (2026-12, upstream 75ed52d): single-file Llama-3-Kimodo-<QUANT>.gguf + tokenizer.gguf in the
  repo root, Q8_0 by default (python scripts/download_gguf_weights.py --model soma-rp-v1.1). The old 35-file
  generated/llm2vec-text-bundle is still used if it is the only encoder present.
  Low VRAM: KIMODO_TEXT_LAYER_CHUNK defaults to 8 here (text encoder runs 8 layers at a time). -TextLayerChunk 32
  keeps every layer in VRAM (about 10 GB with Q8_0).
#>
param(
  [string]$Prompt = "a person walking forward enthusiastically and waving their right hand",
  [int]$Frames = 120,
  [int]$Steps = 50,
  [int]$Seed = 42,
  [ValidateSet("generate", "demo", "diagnose")]
  [string]$Mode = "generate",
  [string]$Model = "models/kimodo-soma-rp-v1.1-f32.gguf",
  [ValidateSet("q8_0", "bf16", "q6_k", "q5_k", "q4_k", "q4_k_m")]
  [string]$TextQuant = "q8_0",
  [string]$TextBundle = "",
  [ValidateRange(1, 32)]
  [int]$TextLayerChunk = 8,
  [string]$OutDir = "output_motion",
  [string]$Addr = "127.0.0.1:8094"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $RepoRoot

# --- Vulkan SDK (needed at configure time; runtime uses system vulkan-1.dll) ---
if (-not $env:VULKAN_SDK -and (Test-Path -LiteralPath "C:\VulkanSDK\1.4.357.0")) {
  $env:VULKAN_SDK = "C:\VulkanSDK\1.4.357.0"
}
if ($env:VULKAN_SDK -and (Test-Path -LiteralPath "$env:VULKAN_SDK\Bin")) {
  $env:PATH = "$env:VULKAN_SDK\Bin;" + $env:PATH
}

# --- Native DLLs (ggml + kimodo) must be on PATH or kmd-*.exe fails to start ---
$env:PATH = "$RepoRoot\build\bin\Release;$RepoRoot\build\Release;" + $env:PATH

# --- Text encoder VRAM use (8 = eight layers at a time; 32 = all resident) ---
if (-not $env:KIMODO_TEXT_LAYER_CHUNK) { $env:KIMODO_TEXT_LAYER_CHUNK = "$TextLayerChunk" }

$QuantFiles = [ordered]@{
  "bf16" = "Llama-3-Kimodo-BF16.gguf"; "q8_0" = "Llama-3-Kimodo-Q8_0.gguf"; "q6_k" = "Llama-3-Kimodo-Q6_K.gguf"
  "q5_k" = "Llama-3-Kimodo-Q5_K.gguf"; "q4_k" = "Llama-3-Kimodo-Q4_K.gguf"; "q4_k_m" = "Llama-3-Kimodo-Q4_K_M.gguf"
}
$LegacyBundle = "generated/llm2vec-text-bundle"

function Resolve-TextBundle {
  param([string]$Quant)
  $file = $QuantFiles[$Quant]
  if ((Test-Path -LiteralPath (Join-Path $RepoRoot $file)) -and (Test-Path -LiteralPath (Join-Path $RepoRoot "tokenizer.gguf"))) { return $file }
  if (Test-Path -LiteralPath (Join-Path $RepoRoot "$LegacyBundle\layer-00.gguf")) {
    Write-Host "Note: $file not found; using the old 35-file bundle in $LegacyBundle."
    return $LegacyBundle
  }
  throw "Text encoder missing: need $file + tokenizer.gguf in $RepoRoot. Run: python scripts/download_gguf_weights.py --model soma-rp-v1.1 --text-quantization $Quant"
}

function Find-Python {
  $candidates = @(
    "D:\Program Files\Python310\python.exe",
    "C:\Program Files\Python310\python.exe",
    "C:\Python310\python.exe"
  )
  foreach ($p in $candidates) { if (Test-Path -LiteralPath $p) { return $p } }
  foreach ($c in @("py", "python", "python3")) {
    try { $hit = (Get-Command $c -ErrorAction Stop).Source; if ($hit) { return $hit } } catch {}
  }
  return $null
}

# --- diagnose mode: system + GPU info, file check, two timed test generations with VRAM peak -> one text file to send ---
if ($Mode -eq "diagnose") {
  $stamp = Get-Date -Format "yyyyMMdd-HHmmss"
  $report = Join-Path $RepoRoot "kimodo-diagnose-$stamp.txt"
  function Log([string]$line) { $line | Out-File -FilePath $report -Append -Encoding utf8; Write-Host $line }
  Log "Kimodo diagnose $(Get-Date -Format s)  folder: $RepoRoot"
  $ver = Join-Path $RepoRoot "VERSION.txt"; if (Test-Path -LiteralPath $ver) { Log ("Package: " + (Get-Content -LiteralPath $ver -Raw).Trim()) }
  try {
    $os = Get-CimInstance Win32_OperatingSystem; Log "Windows: $($os.Caption) $($os.Version)"
    Log ("CPU: " + (Get-CimInstance Win32_Processor | Select-Object -First 1).Name)
    Log ("RAM: {0:N1} GB" -f ((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB))
    foreach ($g in Get-CimInstance Win32_VideoController) { Log "GPU: $($g.Name) | driver $($g.DriverVersion)" }
  } catch { Log "system info failed: $_" }
  $vk = "C:\Windows\System32\vulkan-1.dll"
  if (Test-Path -LiteralPath $vk) { Log ("Vulkan runtime: " + (Get-Item -LiteralPath $vk).VersionInfo.FileVersion) } else { Log "Vulkan runtime: MISSING (vulkan-1.dll)" }
  $smi = (Get-Command nvidia-smi -ErrorAction SilentlyContinue).Source
  if ($smi) { Log ("nvidia-smi: " + ((& $smi --query-gpu=name,driver_version,memory.total --format=csv,noheader) -join " | ")) }
  foreach ($f in @($Model, "tokenizer.gguf") + @($QuantFiles.Values)) {
    $fp = Join-Path $RepoRoot $f
    if (Test-Path -LiteralPath $fp) { Log ("file: {0}  {1:N2} GB" -f $f, ((Get-Item -LiteralPath $fp).Length / 1GB)) }
  }
  Get-ChildItem Env: | Where-Object { $_.Name -like "KIMODO_*" -or $_.Name -like "GGML_*" } | ForEach-Object { Log "env: $($_.Name)=$($_.Value)" }
  $gen = Join-Path $RepoRoot "build\Release\kmd-generate.exe"
  if (-not (Test-Path -LiteralPath $gen)) { Log "kmd-generate.exe MISSING"; exit 1 }
  if (-not $TextBundle) { $TextBundle = Resolve-TextBundle -Quant $TextQuant }
  $promptFile = Join-Path $RepoRoot "diagnose-prompt.txt"; $Prompt | Out-File -FilePath $promptFile -Encoding utf8 -NoNewline
  Log "test: prompt '$Prompt', 150 frames, 100 steps, encoder $TextBundle, KIMODO_TEXT_LAYER_CHUNK=$env:KIMODO_TEXT_LAYER_CHUNK, backend vulkan, KIMODO_PROFILE=1"
  $env:KIMODO_BACKEND = "vulkan"
  $env:KIMODO_PROFILE = "1"          # kimodo.cpp phase timings (text upload/encode, motion steps) in the report
  foreach ($run in 1, 2) {
    $out = Join-Path $RepoRoot "diagnose-output\run$run"; New-Item -ItemType Directory -Path $out -Force | Out-Null
    $errFile = Join-Path $out "stderr.txt"; $outFile = Join-Path $out "stdout.txt"
    $sw = [System.Diagnostics.Stopwatch]::StartNew(); $peak = 0
    $p = Start-Process -FilePath $gen -ArgumentList @("`"$Model`"", "`"$TextBundle`"", "`"$promptFile`"", "150", "100", "42", "`"$out`"") `
         -WorkingDirectory $RepoRoot -NoNewWindow -PassThru -RedirectStandardError $errFile -RedirectStandardOutput $outFile
    $null = $p.Handle                  # keep the handle, or ExitCode comes back empty after the process ends
    while (-not $p.HasExited) {
      if ($smi) { $used = [int](((& $smi --query-gpu=memory.used --format=csv,noheader,nounits) | Select-Object -First 1).Trim()); if ($used -gt $peak) { $peak = $used } }
      Start-Sleep -Milliseconds 500
    }
    $p.WaitForExit(); $sw.Stop()
    Log ("run {0}: exit {1}, {2:N1} s, peak GPU memory {3:N1} GB (whole card, incl. other apps)" -f $run, $p.ExitCode, $sw.Elapsed.TotalSeconds, ($peak / 1024))
    foreach ($l in (Get-Content -LiteralPath $errFile -ErrorAction SilentlyContinue) + (Get-Content -LiteralPath $outFile -ErrorAction SilentlyContinue)) { Log "  | $l" }
  }
  Log ""; Log "Done. Send this file: $report"
  exit 0
}

if ($Mode -eq "demo") {
  $genExe = Join-Path $RepoRoot "build\Release\kmd-generate.exe"
  if (-not (Test-Path -LiteralPath $genExe)) { throw "Missing $genExe. Build first: cmake --build build --config Release" }
  $somaRP = Join-Path $RepoRoot "models\kimodo-soma-rp-v1.1-f32.gguf"
  $outDir = Join-Path $RepoRoot "demo-output"
  $demoArgs = @("-addr", $Addr, "-generator", $genExe, "-soma-rp-model", $somaRP, "-output", $outDir)
  # demo flag per encoder; only encoders that are on disk are passed (the UI defaults to Q8_0)
  $demoFlags = [ordered]@{ "bf16" = "-text-bundle"; "q8_0" = "-text-q8-bundle"; "q6_k" = "-text-q6-bundle"; "q5_k" = "-text-q5-bundle"; "q4_k" = "-text-q4-bundle"; "q4_k_m" = "-text-q4-mixed-bundle" }
  $haveText = $false
  foreach ($q in $demoFlags.Keys) {
    $f = Join-Path $RepoRoot $QuantFiles[$q]
    if (Test-Path -LiteralPath $f) { $demoArgs += @($demoFlags[$q], $f); $haveText = $true }
  }
  if (-not (Test-Path -LiteralPath (Join-Path $RepoRoot "tokenizer.gguf"))) { $haveText = $false }
  if (-not $haveText) {
    $legacy = Join-Path $RepoRoot "generated\llm2vec-text-bundle"
    if (Test-Path -LiteralPath (Join-Path $legacy "layer-00.gguf")) { $demoArgs += @("-text-bundle", $legacy) }
    else { throw "No text encoder found. Run: python scripts/download_gguf_weights.py --model soma-rp-v1.1" }
  }
  Write-Host "Starting demo at http://$Addr (Ctrl+C to stop)..."
  Write-Host "Note: only models with downloaded GGUFs are selectable; others correctly show coming soon."
  $demoExe = Join-Path $RepoRoot "demo\demo.exe"
  $uiLog = Join-Path $RepoRoot ("kimodo-ui-" + (Get-Date -Format "yyyyMMdd-HHmmss") + ".log")
  Write-Host "Logging to $uiLog (send this file if something goes wrong)"
  if (Test-Path -LiteralPath $demoExe) {
    $ErrorActionPreference = "Continue"     # PS 5.1 turns redirected native stderr into errors
    & $demoExe @demoArgs 2>&1 | ForEach-Object { "$(Get-Date -Format HH:mm:ss) $_" } | Tee-Object -FilePath $uiLog -Append
    exit $LASTEXITCODE
  }
  $go = $null
  try { $go = (Get-Command go -ErrorAction Stop).Source } catch {}
  if (-not $go -and (Test-Path -LiteralPath "C:\Program Files\Go\bin\go.exe")) { $go = "C:\Program Files\Go\bin\go.exe" }
  if (-not $go) { throw "Neither demo\demo.exe nor Go found. Re-download the package or install Go from https://go.dev/dl/." }
  $ErrorActionPreference = "Continue"
  & $go run ./demo @demoArgs 2>&1 | ForEach-Object { "$(Get-Date -Format HH:mm:ss) $_" } | Tee-Object -FilePath $uiLog -Append
  exit $LASTEXITCODE
}

# --- generate mode ---
$gen = Join-Path $RepoRoot "build\Release\kmd-generate.exe"
if (-not (Test-Path -LiteralPath $gen)) { throw "Missing $gen. Build first: cmake --build build --config Release" }
if (-not (Test-Path -LiteralPath (Join-Path $RepoRoot $Model))) { throw "Missing $Model. Run: python scripts/download_gguf_weights.py --model soma-rp-v1.1" }
if (-not $TextBundle) { $TextBundle = Resolve-TextBundle -Quant $TextQuant }
elseif (-not (Test-Path -LiteralPath (Join-Path $RepoRoot $TextBundle))) { throw "Text encoder not found at $TextBundle" }
Write-Host "Text encoder: $TextBundle (KIMODO_TEXT_LAYER_CHUNK=$env:KIMODO_TEXT_LAYER_CHUNK)"

$python = Find-Python
if (-not $python) { throw "Python 3.10+ not found. Install it, then: python -m pip install huggingface_hub" }

$promptFile = Join-Path $RepoRoot "prompt.txt"
$Prompt | Out-File -FilePath $promptFile -Encoding utf8 -NoNewline
Write-Host "Prompt: $Prompt"

$genLog = Join-Path $RepoRoot "kimodo-generate.log"
$sw = [System.Diagnostics.Stopwatch]::StartNew()
$ErrorActionPreference = "Continue"
& $gen $Model $TextBundle $promptFile $Frames $Steps $Seed $OutDir 2>&1 | ForEach-Object { "$(Get-Date -Format HH:mm:ss) $_" } | Tee-Object -FilePath $genLog -Append
$code = $LASTEXITCODE; $ErrorActionPreference = "Stop"; $sw.Stop()
"$(Get-Date -Format HH:mm:ss) generate: $Frames frames, $Steps steps, $TextBundle -> exit $code in $([math]::Round($sw.Elapsed.TotalSeconds, 1)) s" | Tee-Object -FilePath $genLog -Append
if ($code -ne 0) { throw "kmd-generate failed with exit code $code (log: $genLog)" }

& $python (Join-Path $RepoRoot "scripts/export_glb.py") --motion-dir (Join-Path $RepoRoot $OutDir) --output (Join-Path $RepoRoot "$OutDir/animation.glb")
if ($LASTEXITCODE -ne 0) { throw "export_glb.py failed with exit code $LASTEXITCODE" }

Write-Host ""
Write-Host "Done. Files in $OutDir\ :"
Get-ChildItem -LiteralPath (Join-Path $RepoRoot $OutDir) | Select-Object Name, Length | Format-Table -AutoSize
Write-Host "Import $OutDir\animation.glb into Blender/Unreal, or run demo mode: .\Launch-Kimodo.ps1 -Mode demo"
