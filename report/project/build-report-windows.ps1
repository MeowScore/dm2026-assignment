# pdflatex + BibTeX build for Windows PowerShell (avoids Git Bash path-list quirks).
$ErrorActionPreference = "Stop"
$rp = $PSScriptRoot
Push-Location $rp
try {
    $env:TEXINPUTS = "$rp\styles;$rp\fonts;"
    $env:TFMFONTS = "$rp\fonts;"
    $env:VFFONTS = "$rp\fonts;"
    $env:BIBINPUTS = "$rp\bib;"
    $env:BSTINPUTS = "$rp\bib;"
    $out = Join-Path $rp "build-course-report"
    New-Item -ItemType Directory -Force -Path $out | Out-Null
    & pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error -file-line-error "-output-directory=$out" course-report.tex | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 1 failed; see $out\course-report.log" }
    & bibtex "$out\course-report" | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "bibtex failed" }
    foreach ($pass in 2..3) {
        & pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error -file-line-error "-output-directory=$out" course-report.tex | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "pdflatex pass $pass failed; see $out\course-report.log" }
    }
    Copy-Item (Join-Path $out "course-report.pdf") (Join-Path $rp "course-report.pdf") -Force
    Write-Host "Built $rp\course-report.pdf"
} finally {
    Pop-Location
}
