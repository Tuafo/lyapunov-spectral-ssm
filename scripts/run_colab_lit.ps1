<#
.SYNOPSIS
Colab L4 GPU launcher for the Track E Literature Benchmark & Ablation Suite.

.EXAMPLE
pwsh -File scripts/run_colab_lit.ps1 -Mode l4 -Gpu L4 -Session lyap-ssm-lit -MaxMinutes 45 -Stop
pwsh -File scripts/run_colab_lit.ps1 -Mode smoke -Gpu L4 -Session lyap-ssm-lit -MaxMinutes 15 -Stop
#>
param(
    [ValidateSet("smoke", "l4")]
    [string]$Mode = "l4",
    [ValidateSet("L4")]
    [string]$Gpu = "L4",
    [string]$Session = "lyap-ssm-lit",
    [string]$Seeds = "",
    [int]$Steps = 0,
    [double]$BudgetMin = 35.0,
    [string]$OutName = "literature_benchmark_results.json",
    [int]$StallMinutes = 15,
    [ValidateRange(5, 45)]
    [int]$MaxMinutes = 45,
    [switch]$Stop = $true
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$SafeSess = ($Session -replace '[^a-zA-Z0-9_-]', '_')
$Archive = Join-Path $env:TEMP "lyap_ssm_lit_${SafeSess}_${PID}.tar.gz"
$RemoteScript = Join-Path $env:TEMP "lyap_ssm_lit_${SafeSess}_${PID}_remote.py"
$LocalResultsDir = Join-Path $RepoRoot "results"
$LocalFigsDir = Join-Path $LocalResultsDir "figures"
New-Item -ItemType Directory -Force -Path $LocalResultsDir | Out-Null
New-Item -ItemType Directory -Force -Path $LocalFigsDir | Out-Null

function Assert-Ok([string]$Step) {
    if ($LASTEXITCODE -ne 0) {
        throw "Step '$Step' failed with exit code $LASTEXITCODE."
    }
}

$ExtraArgs = @()
if ($Seeds -ne "") { $ExtraArgs += "`"--seeds`", `"$Seeds`"" }
if ($Steps -gt 0) { $ExtraArgs += "`"--steps`", `"$Steps`"" }
if ($BudgetMin -gt 0) {
    $CappedBudget = [Math]::Min(35.0, [Math]::Min($BudgetMin, [Math]::Max(5.0, $MaxMinutes - 3.0)))
    $ExtraArgs += "`"--max-minutes`", `"$CappedBudget`""
}
$ExtraPy = if ($ExtraArgs.Count -gt 0) { ($ExtraArgs -join ", ") + "," } else { "" }

try {
    Write-Host "[1/4] Archiving lyapunov-spectral-ssm HEAD -> $Archive (Mode: $Mode, Gpu: $Gpu)" -ForegroundColor Cyan
    git -C $RepoRoot archive --format=tar.gz -o $Archive HEAD
    Assert-Ok "git archive"

    $RemoteCode = @"
import importlib.util, os, signal, subprocess, sys, tarfile, threading, time

def run_live(cmd, env=None, stall_sec=0, max_sec=0):
    print(">>>", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    assert p.stdout is not None
    t0 = time.monotonic()
    last_out = [t0]
    done = threading.Event()
    def _watchdog():
        while not done.wait(15.0):
            now = time.monotonic()
            if (max_sec > 0 and now - t0 >= max_sec) or (stall_sec > 0 and now - last_out[0] >= stall_sec):
                print("[WATCHDOG] Timeout/stall reached; terminating.", flush=True)
                try:
                    p.send_signal(signal.SIGABRT if os.name != "nt" else signal.SIGTERM)
                except Exception:
                    p.kill()
                return
    threading.Thread(target=_watchdog, daemon=True).start()
    for line in p.stdout:
        last_out[0] = time.monotonic()
        print(line, end="", flush=True)
    rc = p.wait()
    done.set()
    if rc != 0:
        raise RuntimeError(f"Command exited with code {rc}: {' '.join(cmd)}")

workdir = "/content/lyapunov-spectral-ssm"
os.makedirs(workdir, exist_ok=True)
with tarfile.open("/content/lyap_ssm_lit.tar.gz", "r:gz") as tf:
    tf.extractall(workdir)
os.chdir(workdir)
os.makedirs("results/figures", exist_ok=True)

run_live(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
run_live([sys.executable, "-m", "pip", "install", "-q", "-e", ".", "--no-deps", "--no-build-isolation"])
if importlib.util.find_spec("matplotlib") is None:
    run_live([sys.executable, "-m", "pip", "install", "-q", "matplotlib"])

cpu_env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", PYTHONUNBUFFERED="1")
run_live([sys.executable, "-u", "tests/test_literature_smoke.py"], env=cpu_env, stall_sec=300, max_sec=300)

gpu_env = dict(os.environ, PYTHONUNBUFFERED="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
out_json = "/content/lyapunov-spectral-ssm/results/$OutName"
cmd = [sys.executable, "-X", "faulthandler", "-u", "experiments/run_literature_benchmark.py",
       "--mode", "$Mode", "--device", "cuda", $ExtraPy "--out", out_json]
run_live(cmd, env=gpu_env, stall_sec=max(0, int($StallMinutes)) * 60, max_sec=max(0, int($MaxMinutes)) * 60)

fig_cmd = [sys.executable, "-u", "scripts/generate_paper_figures.py",
           "--input", out_json, "--out-dir", "/content/lyapunov-spectral-ssm/results/figures"]
run_live(fig_cmd, env=cpu_env, stall_sec=180, max_sec=180)
"@
    [System.IO.File]::WriteAllText($RemoteScript, $RemoteCode, (New-Object System.Text.UTF8Encoding($false)))

    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $statusOut = (colab status -s $Session 2>&1 | Out-String)
    $statusRc = $LASTEXITCODE
    $ErrorActionPreference = $prevEap
    $hasSession = ($statusRc -eq 0) -and ($statusOut -match "Status:") -and ($statusOut -notmatch "not found")

    if ($hasSession) {
        Write-Host "[2/4] Reusing Colab session '$Session': $($statusOut.Trim())" -ForegroundColor Green
    } else {
        Write-Host "[2/4] Provisioning Colab $Gpu session '$Session'..." -ForegroundColor Cyan
        colab new -s $Session --gpu $Gpu
        Assert-Ok "colab new"
    }

    Write-Host "[3/4] Uploading archive & running literature benchmark mode='$Mode'..." -ForegroundColor Cyan
    colab upload -s $Session $Archive /content/lyap_ssm_lit.tar.gz
    Assert-Ok "colab upload"
    $execFailed = $false
    colab exec -s $Session --timeout 0 -f $RemoteScript
    if ($LASTEXITCODE -ne 0) {
        $execFailed = $true
        Write-Host "[WARN] colab exec failed ($LASTEXITCODE); attempting partial results download..." -ForegroundColor Yellow
    }

    $LocalOut = Join-Path $LocalResultsDir $OutName
    Write-Host "[4/4] Downloading literature benchmark results -> $LocalOut" -ForegroundColor Cyan
    colab download -s $Session "/content/lyapunov-spectral-ssm/results/$OutName" $LocalOut
    $dlRc = $LASTEXITCODE
    if ($execFailed) { throw "colab exec failed (partial download attempted -> $LocalOut)." }
    if ($dlRc -ne 0) { throw "colab download failed with exit code $dlRc." }
    Write-Host "Done! Saved literature benchmark results to $LocalOut" -ForegroundColor Green
} finally {
    if ($Stop) {
        Write-Host "Stopping Colab session '$Session' (-Stop)..." -ForegroundColor Yellow
        $prevStop = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        colab stop -s $Session 2>&1 | Out-Host
        $ErrorActionPreference = $prevStop
    }
    Remove-Item -Force -ErrorAction SilentlyContinue $RemoteScript, $Archive
}
