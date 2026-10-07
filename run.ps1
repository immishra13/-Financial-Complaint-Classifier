$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot

$env:NLTK_DATA = Join-Path $projectRoot "data\nltk_data"
$env:STREAMLIT_CONFIG_DIR = Join-Path $projectRoot ".runtime\streamlit"
$env:STREAMLIT_BROWSER_GATHER_USAGE_STATS = "false"
New-Item -ItemType Directory -Path $env:STREAMLIT_CONFIG_DIR -Force | Out-Null

& (Join-Path $projectRoot ".venv\Scripts\python.exe") -m streamlit run app.py --server.address=127.0.0.1 --server.port=8501
