# Downloads the ONNX Runtime (DirectML) and DirectML NuGet packages into cpp/astm_review_app/third_party,
# where CMakePresets.json's "windows" preset expects them. Run from cpp/astm_review_app:
#   powershell -ExecutionPolicy Bypass -File tools\fetch_windows_deps.ps1
param(
  [string]$OrtVersion = "1.24.4",   # Microsoft.ML.OnnxRuntime.DirectML
  [string]$DmlVersion = "1.15.4"    # Microsoft.AI.DirectML (the version that ORT package depends on)
)
$ErrorActionPreference = "Stop"
$root = Join-Path $PSScriptRoot "..\third_party"
New-Item -ItemType Directory -Force -Path $root | Out-Null

function Get-NuGet($id, $version, $dest) {
  $lower = $id.ToLower()
  $url = "https://api.nuget.org/v3-flatcontainer/$lower/$version/$lower.$version.nupkg"
  $zip = Join-Path $env:TEMP "$lower.$version.zip"
  Write-Host "Downloading $id $version"
  Invoke-WebRequest -Uri $url -OutFile $zip
  if (Test-Path $dest) { Remove-Item -Recurse -Force $dest }
  Expand-Archive -Path $zip -DestinationPath $dest
  Remove-Item $zip
}

Get-NuGet "Microsoft.ML.OnnxRuntime.DirectML" $OrtVersion (Join-Path $root "onnxruntime-directml")
Get-NuGet "Microsoft.AI.DirectML" $DmlVersion (Join-Path $root "directml")
Write-Host "Done. ONNXRUNTIME_ROOT=third_party\onnxruntime-directml, DIRECTML_ROOT=third_party\directml"
