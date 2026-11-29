# Uploads every Markdown file in sample-data/ to the running API.
# Usage: ./scripts/seed.ps1 [-Api http://localhost:5080]
param([string]$Api = "http://localhost:5080")

$dataDir = Join-Path $PSScriptRoot "..\..\sample-data"

Get-ChildItem -Path $dataDir -Filter *.md | ForEach-Object {
    $content = Get-Content $_.FullName -Raw
    $title = ((Get-Content $_.FullName -First 1) -replace '^# ', '')
    $body = @{ title = $title; fileName = $_.Name; content = $content } | ConvertTo-Json
    Write-Host "Uploading $($_.Name) ..."
    Invoke-RestMethod -Method Post -Uri "$Api/api/documents/text" -ContentType "application/json" -Body $body
}

Write-Host "`nIngestion runs in the background. Check progress: Invoke-RestMethod $Api/api/documents"
