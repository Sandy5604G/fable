# PowerShell Screen Recorder for FABLE 3.0.0 Demo Video (Windows 1080p)
param(
    [ValidateSet("screen", "screen+mic")]
    [string]$Mode = "screen",
    [int]$Fps = 30,
    [string]$MicDevice = ""
)

$ErrorActionPreference = "Stop"

$ffmpeg = "D:\05_Software_Installers_and_Tools\Dev_Tools\ffmpeg-9.0.1-essentials_build\ffmpeg-9.0.1-essentials_build\bin\ffmpeg.exe"
if (-not (Test-Path $ffmpeg)) {
    $cmd = Get-Command ffmpeg -ErrorAction SilentlyContinue
    if ($cmd) { $ffmpeg = $cmd.Source } else { throw "ffmpeg.exe not found." }
}

$outDir = Join-Path $PSScriptRoot "..\outputs\videos"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$outFile = Join-Path $outDir "fable_demo_$stamp.mp4"

Write-Host "========================================================"
Write-Host "  FABLE 3.0.0 - Windows Screen Recorder"
Write-Host "========================================================"
Write-Host "FFmpeg : $ffmpeg"
Write-Host "Output : $outFile"
Write-Host "Stop   : Press 'q' in this window to stop and finalize MP4"
Write-Host ""

if ($Mode -eq "screen+mic") {
    if (-not $MicDevice) {
        Write-Host "Listing DirectShow audio devices..."
        & $ffmpeg -list_devices true -f dshow -i dummy
        $MicDevice = Read-Host "Enter exact microphone device name from above"
    }
    & $ffmpeg -y -f gdigrab -framerate $Fps -i desktop -f dshow -i "audio=$MicDevice" `
        -c:v libx264 -preset veryfast -crf 22 -pix_fmt yuv420p -c:a aac -b:a 192k $outFile
} else {
    & $ffmpeg -y -f gdigrab -framerate $Fps -i desktop `
        -c:v libx264 -preset veryfast -crf 22 -pix_fmt yuv420p $outFile
}

Write-Host "Saved recording to: $outFile"
