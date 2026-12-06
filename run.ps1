<#
.SYNOPSIS
    Raccourcis de reproduction du projet RAG « Code du travail ».

.EXAMPLE
    .\run.ps1 setup
    .\run.ps1 build
    .\run.ps1 ask -Question "Quelle est la durée du congé annuel payé ?"
    .\run.ps1 eval
    .\run.ps1 serve
#>
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet('setup', 'models', 'corpus', 'build', 'ask', 'chat', 'eval', 'ablate', 'serve', 'test', 'traces')]
    [string]$Task,

    [string]$Question = "Quelle est la durée du congé annuel payé ?",
    [string]$Mode = "",
    [string]$RagasModes = ""
)

$ErrorActionPreference = "Stop"
$py = if (Test-Path ".venv\Scripts\python.exe") { ".venv\Scripts\python.exe" } else { "python" }

function Invoke-Cli {
    param([string[]]$Arguments)
    & $py -m codtravail_rag.cli @Arguments
}

switch ($Task) {
    'setup' {
        if (-not (Test-Path ".venv")) { python -m venv .venv }
        & $py -m pip install --upgrade pip
        & $py -m pip install -r requirements.txt
        & $py -m pip install --no-deps -e .
        Write-Host "`nInstallation terminée. Étape suivante : .\run.ps1 models" -ForegroundColor Green
    }
    'models' {
        ollama pull bge-m3
        ollama pull qwen3:8b
    }
    'corpus' {
        & $py scripts\download_corpus.py
    }
    'build' {
        Invoke-Cli @('build')
    }
    'ask' {
        if ($Mode) { Invoke-Cli @('ask', $Question, '--mode', $Mode) }
        else { Invoke-Cli @('ask', $Question) }
    }
    'chat' {
        Invoke-Cli @('chat')
    }
    'ablate' {
        Invoke-Cli @('ablate', '--modes', 'dense,bm25,hybrid,hybrid+rerank')
    }
    'eval' {
        $ragas = if ($RagasModes) { $RagasModes } else { 'hybrid+rerank' }
        Invoke-Cli @('eval', '--modes', 'dense,hybrid,hybrid+rerank', '--ragas-modes', $ragas)
    }
    'serve' {
        Invoke-Cli @('serve')
    }
    'traces' {
        Invoke-Cli @('traces')
    }
    'test' {
        & $py -m pytest -q
    }
}
