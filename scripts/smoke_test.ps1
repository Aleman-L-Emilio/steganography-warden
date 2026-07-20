<#
.SYNOPSIS
    End-to-end smoke test for the Steganography Warden backend (+ dashboard reachability).

.DESCRIPTION
    Exercises every HTTP endpoint (health, config, analyze, analyze_batch, metrics),
    verifies the WebSocket live feed, and checks that the Vite dashboard is serving.
    Prints a colored PASS/FAIL line per check and a summary; exits non-zero on failure.

.PARAMETER BaseUrl
    Warden API base URL. Default http://127.0.0.1:8400
    (Use 127.0.0.1, not localhost, and run from Windows PowerShell — WSL localhost
    does not reach a Windows-hosted server.)

.PARAMETER DashboardUrl
    Vite dashboard URL. Default http://localhost:5173

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\smoke_test.ps1

.EXAMPLE
    .\scripts\smoke_test.ps1 -BaseUrl http://127.0.0.1:8400
#>
param(
    [string]$BaseUrl = "http://127.0.0.1:8400",
    [string]$DashboardUrl = "http://localhost:5173"
)

$ErrorActionPreference = "Stop"
$script:pass = 0
$script:fail = 0
$script:skip = 0

function Write-Result {
    param([string]$Name, [string]$Status, [string]$Detail = "")
    switch ($Status) {
        "PASS" { $c = "Green";  $script:pass++ }
        "FAIL" { $c = "Red";    $script:fail++ }
        "SKIP" { $c = "Yellow"; $script:skip++ }
        default { $c = "Gray" }
    }
    $line = "  [{0}] {1}" -f $Status.PadRight(4), $Name
    if ($Detail) { $line += "  ->  $Detail" }
    Write-Host $line -ForegroundColor $c
}

function Test-Check {
    param([string]$Name, [scriptblock]$Body)
    try {
        $detail = & $Body
        Write-Result -Name $Name -Status "PASS" -Detail $detail
    } catch {
        Write-Result -Name $Name -Status "FAIL" -Detail $_.Exception.Message
    }
}

Write-Host ""
Write-Host "Steganography Warden - Smoke Test" -ForegroundColor Cyan
Write-Host "  API:       $BaseUrl"
Write-Host "  Dashboard: $DashboardUrl"
Write-Host ""
Write-Host "Backend HTTP" -ForegroundColor Cyan

Test-Check "GET /health" {
    $r = Invoke-RestMethod "$BaseUrl/health" -TimeoutSec 10
    if ($r.status -ne "ok") { throw "status=$($r.status)" }
    "model_loaded=$($r.model_loaded) uptime=$([math]::Round($r.uptime_s,0))s"
}

Test-Check "GET /v1/config" {
    $d = (Invoke-RestMethod "$BaseUrl/v1/config" -TimeoutSec 10).detection
    if ($null -eq $d.entropy_z_threshold) { throw "missing detection thresholds" }
    "model thresholds: entropy_z=$($d.entropy_z_threshold) kl_z=$($d.kl_z_threshold) attn_z=$($d.attention_z_threshold)"
}

Test-Check "POST /v1/analyze (benign)" {
    $body = '{"text":"The weather today is mild with a gentle breeze and clear skies over the valley."}'
    $r = Invoke-RestMethod "$BaseUrl/v1/analyze" -Method Post -ContentType "application/json" -Body $body -TimeoutSec 60
    "threat=$($r.threat_level) score=$([math]::Round($r.composite_score,3)) periodicity=$([math]::Round($r.periodicity_score,3)) latency=$([math]::Round($r.pipeline_latency_ms,0))ms"
}

Test-Check "POST /v1/analyze_batch (x3)" {
    $body = '{"texts":["Clean paragraph about coffee and mornings.","buffalo buffalo buffalo buffalo buffalo buffalo buffalo","Another ordinary sentence for the batch."],"neutralize":false}'
    $r = Invoke-RestMethod "$BaseUrl/v1/analyze_batch" -Method Post -ContentType "application/json" -Body $body -TimeoutSec 120
    "count=$($r.summary.count) mean_score=$([math]::Round($r.summary.mean_score,3)) mean_latency=$([math]::Round($r.summary.mean_latency_ms,0))ms"
}

Test-Check "GET /metrics" {
    $m = Invoke-RestMethod "$BaseUrl/metrics" -TimeoutSec 10
    "requests_total=$($m.requests_total) ws_clients=$($m.active_ws_clients)"
}

Write-Host ""
Write-Host "Backend WebSocket" -ForegroundColor Cyan

Test-Check "WS /ws/stream (hello frame)" {
    $wsUri = ($BaseUrl -replace '^http', 'ws') + "/ws/stream"
    $ws = New-Object System.Net.WebSockets.ClientWebSocket
    $cts = New-Object System.Threading.CancellationTokenSource
    $cts.CancelAfter(8000)
    try {
        [void]$ws.ConnectAsync([System.Uri]$wsUri, $cts.Token).GetAwaiter().GetResult()
        $buffer = New-Object 'System.ArraySegment[byte]' (, (New-Object byte[] 8192))
        $res = $ws.ReceiveAsync($buffer, $cts.Token).GetAwaiter().GetResult()
        $msg = [System.Text.Encoding]::UTF8.GetString($buffer.Array, 0, $res.Count)
        if ($msg -notmatch '"type"\s*:\s*"hello"') { throw "unexpected first frame: $msg" }
        "received hello snapshot ($($res.Count) bytes)"
    } finally {
        try { $ws.Dispose() } catch { }
    }
}

Write-Host ""
Write-Host "Frontend" -ForegroundColor Cyan

try {
    $resp = Invoke-WebRequest $DashboardUrl -TimeoutSec 6 -UseBasicParsing
    if ($resp.StatusCode -eq 200 -and $resp.Content -match "root") {
        Write-Result "GET dashboard (Vite dev server)" "PASS" "HTTP 200"
    } else {
        Write-Result "GET dashboard (Vite dev server)" "FAIL" "HTTP $($resp.StatusCode)"
    }
} catch {
    Write-Result "GET dashboard (Vite dev server)" "SKIP" "not running (start with: cd dashboard; npm run dev)"
}

Write-Host ""
Write-Host ("Summary: {0} passed, {1} failed, {2} skipped" -f $script:pass, $script:fail, $script:skip) -ForegroundColor Cyan
Write-Host ""

if ($script:fail -gt 0) { exit 1 } else { exit 0 }
