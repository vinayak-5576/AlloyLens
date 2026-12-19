<#
.SYNOPSIS
Launch AlloyLens FastAPI backend (port 8000) and Vite React frontend (port 5173).
Validates .venv, Python dependencies, frozen model registries, frontend dependencies,
port availability, and HTTP service readiness for offline local execution.
#>
[CmdletBinding()]
param(
    [switch]$OpenBrowser,
    [switch]$CheckOnly,
    [switch]$SmokeTest,
    [int]$TimeoutSeconds = 45
)

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPython = Join-Path $RootDir ".venv\Scripts\python.exe"
$VenvUvicorn = Join-Path $RootDir ".venv\Scripts\uvicorn.exe"
$FrontendDir = Join-Path $RootDir "frontend"

function Test-PortListening {
    param([int]$Port)
    try {
        $conns = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
        if ($conns) {
            return $conns | Select-Object -First 1
        }
    } catch {
        # Fallback if Get-NetTCPConnection is restricted
        $client = New-Object System.Net.Sockets.TcpClient
        try {
            $iar = $client.BeginConnect("127.0.0.1", $Port, $null, $null)
            $ok = $iar.AsyncWaitHandle.WaitOne(250, $false)
            if ($ok -and $client.Connected) {
                return [PSCustomObject]@{ LocalPort = $Port; OwningProcess = "unknown" }
            }
        } finally {
            $client.Close()
        }
    }
    return $null
}

function Assert-Prerequisites {
    if (-not (Test-Path $VenvPython)) {
        throw "Python interpreter missing at $VenvPython. Create .venv and install requirements first."
    }
    if (-not (Test-Path $VenvUvicorn)) {
        throw "Uvicorn missing at $VenvUvicorn. Run '.\.venv\Scripts\pip.exe install -r requirements.txt'."
    }
    if (-not (Test-Path (Join-Path $FrontendDir "node_modules"))) {
        throw "Frontend node_modules missing in $FrontendDir. Run 'cd frontend; npm install' first."
    }

    $requiredRegistries = @(
        "artifacts\registry.json",
        "artifacts\durability_registry.json",
        "artifacts\durability\fatigue_route_guard.json"
    )
    foreach ($rel in $requiredRegistries) {
        $full = Join-Path $RootDir $rel
        if (-not (Test-Path $full)) {
            throw "Required frozen registry artifact missing: $full"
        }
    }

    $depCheck = & $VenvPython -c "import fastapi, uvicorn, pandas, numpy, sklearn, xgboost; print('deps_ok')" 2>&1
    if ($LASTEXITCODE -ne 0 -or ($depCheck -notmatch "deps_ok")) {
        throw "Required Python runtime package check failed: $depCheck"
    }

    foreach ($port in @(8000, 5173)) {
        $busy = Test-PortListening -Port $port
        if ($busy) {
            throw "Port $port is already occupied (PID: $($busy.OwningProcess)). Stop the existing process before launching AlloyLens."
        }
    }
}

Assert-Prerequisites
Write-Host "[OK] Python .venv, ML dependencies, frozen registries, frontend node_modules, and ports (8000, 5173) verified." -ForegroundColor Green

if ($CheckOnly) {
    exit 0
}

$env:PYTHONPATH = "$RootDir;$RootDir\src"
$ApiProc = $null
$UiProc = $null

try {
    Write-Host "Starting AlloyLens FastAPI backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
    $ApiProc = Start-Process -FilePath $VenvUvicorn -ArgumentList "api.main:app", "--host", "127.0.0.1", "--port", "8000" -WorkingDirectory $RootDir -PassThru -NoNewWindow

    Write-Host "Starting AlloyLens Frontend on http://127.0.0.1:5173/ ..." -ForegroundColor Cyan
    $UiProc = Start-Process -FilePath "npm.cmd" -ArgumentList "run", "dev", "--", "--host", "127.0.0.1", "--port", "5173", "--strictPort" -WorkingDirectory $FrontendDir -PassThru -NoNewWindow

    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    $apiReady = $false
    $uiReady = $false
    $healthData = $null

    while ((Get-Date) -lt $deadline) {
        if ($ApiProc.HasExited) {
            throw "Backend process exited unexpectedly with code $($ApiProc.ExitCode)."
        }
        if ($UiProc.HasExited) {
            throw "Frontend process exited unexpectedly with code $($UiProc.ExitCode)."
        }

        if (-not $apiReady) {
            try {
                $resp = Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/v1/health" -TimeoutSec 2
                if ($resp.status -eq "ok" -and $resp.engines.steel.available -and $resp.engines.creep.available -and $resp.engines.fatigue.available) {
                    $apiReady = $true
                    $healthData = $resp
                }
            } catch { }
        }

        if (-not $uiReady) {
            try {
                $uiResp = Invoke-WebRequest -Uri "http://127.0.0.1:5173/" -UseBasicParsing -TimeoutSec 2
                if ($uiResp.StatusCode -eq 200) {
                    $uiReady = $true
                }
            } catch { }
        }

        if ($apiReady -and $uiReady) {
            break
        }
        Start-Sleep -Milliseconds 500
    }

    if (-not ($apiReady -and $uiReady)) {
        throw "Timed out after $TimeoutSeconds s waiting for service readiness (apiReady=$apiReady, uiReady=$uiReady)."
    }

    Write-Host ""
    Write-Host "AlloyLens Research Workbench is live (offline-ready local mode):" -ForegroundColor Green
    Write-Host "  Dashboard : http://127.0.0.1:5173/"
    Write-Host "  API Docs  : http://127.0.0.1:8000/docs"
    Write-Host "  Health    : http://127.0.0.1:8000/api/v1/health"
    Write-Host "  Engines   : steel=$($healthData.engines.steel.version), creep=$($healthData.engines.creep.version), fatigue=$($healthData.engines.fatigue.guard_version)"

    if ($SmokeTest) {
        Write-Host "[SmokeTest] Clean boot and health readiness verified; stopping temporary processes." -ForegroundColor Yellow
        exit 0
    }

    Write-Host "Press Ctrl+C to stop both services."
    if ($OpenBrowser) {
        Start-Process "http://127.0.0.1:5173/"
    }

    Wait-Process -Id $ApiProc.Id, $UiProc.Id
} finally {
    if ($UiProc -and -not $UiProc.HasExited) {
        Stop-Process -Id $UiProc.Id -Force -ErrorAction SilentlyContinue
        # Also ensure child node/vite process bound to port 5173 terminates on SmokeTest / Ctrl+C
        try {
            Get-NetTCPConnection -LocalPort 5173 -State Listen -ErrorAction SilentlyContinue | ForEach-Object {
                Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue
            }
        } catch { }
    }
    if ($ApiProc -and -not $ApiProc.HasExited) {
        Stop-Process -Id $ApiProc.Id -Force -ErrorAction SilentlyContinue
    }
}
