# 双击桌面图标时由 Windows PowerShell 启动，所有路径相对脚本位置。
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\python.exe'
$folder = Join-Path $root 'runtime\desktop\workbench'
$state = Join-Path $folder 'active.json'
$log = Join-Path $folder 'startup.log'
$form = $null
try {
    [IO.Directory]::CreateDirectory($folder) | Out-Null
    foreach ($path in @($python,(Join-Path $root 'desktop_launch.py'),(Join-Path $root 'app.py'))) {
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
            throw "缺少启动文件 $path"
        }
    }
    $config = New-Object System.Diagnostics.ProcessStartInfo
    $config.FileName = $python
    $config.WorkingDirectory = $root
    $config.Arguments = '-E -s -B -X utf8 desktop_launch.py'
    $config.UseShellExecute = $false
    $config.CreateNoWindow = $true
    $config.RedirectStandardError = $true
    $config.StandardErrorEncoding = [Text.Encoding]::UTF8
    $service = [Diagnostics.Process]::Start($config)
    $errors = $service.StandardError.ReadToEndAsync()
    # 已打开的窗口由 Python 直接激活，只有首次加载较慢时才显示进度。
    $timer = [Diagnostics.Stopwatch]::StartNew()
    while (-not $service.WaitForExit(150)) {
        if ($timer.Elapsed.TotalSeconds -lt 1.2) { continue }
        if (Test-Path -LiteralPath $state) {
            try {
                $info = [IO.File]::ReadAllText($state) | ConvertFrom-Json
                if ($info.status -eq 'connected') { break }
            } catch { }
        }
        if ($timer.Elapsed.TotalSeconds -gt 15) { break }
        if (-not $form) {
            Add-Type -AssemblyName System.Windows.Forms,System.Drawing
            $form = New-Object Windows.Forms.Form
            $form.Text = 'RailVision'
            $form.StartPosition = 'CenterScreen'
            $form.FormBorderStyle = 'FixedDialog'
            $form.ControlBox = $false
            $form.ClientSize = New-Object Drawing.Size(380,94)
            $form.BackColor = [Drawing.Color]::FromArgb(14,28,46)
            $label = New-Object Windows.Forms.Label
            $label.ForeColor = [Drawing.Color]::White
            $label.Font = New-Object Drawing.Font('Microsoft YaHei UI',11)
            $label.AutoSize = $true
            $label.Location = New-Object Drawing.Point(20,16)
            $label.Text = '正在打开 RailVision 离线工作台…'
            $bar = New-Object Windows.Forms.ProgressBar
            $bar.Location = New-Object Drawing.Point(22,58)
            $bar.Size = New-Object Drawing.Size(336,10)
            $bar.Style = 'Marquee'
            $form.Controls.Add($label)
            $form.Controls.Add($bar)
            $form.Show()
        }
        [Windows.Forms.Application]::DoEvents()
    }
    if ($form) { $form.Dispose(); $form = $null }
    $service.WaitForExit()
    if ($service.ExitCode -ne 0) {
        [IO.File]::WriteAllText($log, $errors.Result)
        throw "本机 Python 退出，错误码 $($service.ExitCode)。请查看 $log"
    }
} catch {
    if ($form) { $form.Dispose() }
    $detail = $_.Exception.Message
    $message = "RailVision 未能正常启动。$detail" + [Environment]::NewLine + "可尝试项目目录中的「打开RailVision.bat」。"
    (New-Object -ComObject WScript.Shell).Popup($message,0,'RailVision',16) | Out-Null
}
