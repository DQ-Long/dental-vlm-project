# M0 环境安装：torch(cu128, 适配 RTX 5070 / sm_120) + ultralytics
$ErrorActionPreference = 'Stop'
$root = 'F:\dental-vlm-project'
$py = "$root\.venv\Scripts\python.exe"
$log = "$root\logs\install.log"

function Log($msg) {
  $line = "[{0}] {1}" -f (Get-Date -Format 'HH:mm:ss'), $msg
  Write-Host $line
  Add-Content -Path $log -Value $line -Encoding utf8
}

Log "pip upgrade"
& $py -m pip install --upgrade pip --quiet 2>&1 | Tee-Object -FilePath $log -Append

Log "install torch cu128 (this is the big download, ~2.5-3GB)"
& $py -m pip install --no-cache-dir --timeout 120 `
  torch==2.9.0 torchvision==0.24.0 `
  --index-url https://download.pytorch.org/whl/cu128 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -ne 0) { Log "TORCH_INSTALL_FAILED code=$LASTEXITCODE"; exit 1 }
Log "torch installed"

Log "install ultralytics + deps"
& $py -m pip install --timeout 120 ultralytics opencv-python pandas pyyaml openpyxl 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -ne 0) { Log "ULTRALYTICS_INSTALL_FAILED code=$LASTEXITCODE"; exit 1 }

Log "verify"
& $py -c "import torch, torchvision, ultralytics, cv2, numpy; print('torch', torch.__version__); print('cuda_available', torch.cuda.is_available()); print('cuda_ver', torch.version.cuda); print('device', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE'); print('capability', torch.cuda.get_device_capability(0) if torch.cuda.is_available() else 'NONE'); print('ultralytics', ultralytics.__version__); print('cv2', cv2.__version__)" 2>&1 | Tee-Object -FilePath $log -Append
Log "DONE exit=$LASTEXITCODE"
