# Đóng gói ChessVision cho Windows bằng PyInstaller (chế độ onedir).
$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $PSScriptRoot
Push-Location $RootDir
try {
    $PyArgs = @(
        "-m", "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--windowed",
        "--name", "ChessVision",
        "--contents-directory", ".",
        "--add-data", "assets\pieces;assets\pieces",
        "--add-data", "configs;configs",
        "--collect-all", "torch",
        "--collect-all", "torchvision"
    )

    if (Test-Path "models") {
        $PyArgs += @("--add-data", "models;models")
    }

    $PyArgs += "run_app.py"

    python @PyArgs
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }

    Write-Host "Da dong goi xong tai: $RootDir\dist\ChessVision"
} finally {
    Pop-Location
}
