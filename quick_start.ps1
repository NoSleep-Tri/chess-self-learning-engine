# Chạy bằng cách: powershell -ExecutionPolicy Bypass -File quick_start.ps1
# Hoặc click chuột phải -> Run with PowerShell

Write-Host "=== 1. Kiem tra ma hoa nuoc di ===" -ForegroundColor Cyan
python test_encoding.py

Write-Host "`n=== 2. Smoke test (1 van) ===" -ForegroundColor Cyan
python train.py --smoke-test

$answer = Read-Host "`nBat dau huan luyen khong? (y/n)"
if ($answer -eq "y" -or $answer -eq "Y") {
    Write-Host "Dang huan luyen. Nhan Ctrl+C de luu checkpoint va thoat." -ForegroundColor Green
    python train.py
}
