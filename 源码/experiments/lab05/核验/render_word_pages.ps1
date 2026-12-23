$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
$taskRoot = Split-Path -Parent $PSScriptRoot
$taskDoc = Join-Path $taskRoot '低资源语言RAG课程实验报告.docx'
$taskOut = Join-Path $PSScriptRoot 'render_20261222'
[void][IO.Directory]::CreateDirectory($taskOut)
$taskWord = New-Object -ComObject Word.Application
$taskInitialDocs = $taskWord.Documents.Count
$taskOpened = $null
try {
    $taskWord.Visible = $false
    $taskWord.DisplayAlerts = 0
    $taskWord.AutomationSecurity = 3
    $taskOpened = $taskWord.Documents.Open($taskDoc, $false, $true)
    $taskOpened.Repaginate()
    $taskOpened.Fields.Update() | Out-Null
    $taskPages = $taskOpened.ActiveWindow.Panes.Item(1).Pages
    $taskCount = $taskPages.Count
    Write-Output ('pages=' + $taskCount)
    $taskDetails = @()
    for ($taskIndex = 1; $taskIndex -le $taskCount; $taskIndex++) {
        [byte[]]$taskBits = $taskPages.Item($taskIndex).EnhMetaFileBits
        $taskEmf = Join-Path $taskOut ('page-{0:D2}.emf' -f $taskIndex)
        [IO.File]::WriteAllBytes($taskEmf, $taskBits)
        $taskStream = [IO.MemoryStream]::new($taskBits, 0, $taskBits.Length)
        $taskVector = [Drawing.Image]::FromStream($taskStream)
        $taskWidth = [int][math]::Round($taskOpened.PageSetup.PageWidth / 72 * 150)
        $taskHeight = [int][math]::Round($taskOpened.PageSetup.PageHeight / 72 * 150)
        $taskBitmap = [Drawing.Bitmap]::new($taskWidth, $taskHeight)
        $taskBitmap.SetResolution(150,150)
        $taskGraphics = [Drawing.Graphics]::FromImage($taskBitmap)
        $taskGraphics.Clear([Drawing.Color]::White)
        $taskGraphics.SmoothingMode = [Drawing.Drawing2D.SmoothingMode]::HighQuality
        $taskGraphics.InterpolationMode = [Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
        $taskGraphics.DrawImage($taskVector, [Drawing.Rectangle]::new(0,0,$taskWidth,$taskHeight))
        $taskPng = Join-Path $taskOut ('page-{0:D2}.png' -f $taskIndex)
        $taskBitmap.Save($taskPng,[Drawing.Imaging.ImageFormat]::Png)
        $taskDetails += [PSCustomObject]@{page=$taskIndex;png=$taskPng;width=$taskWidth;height=$taskHeight;emfBytes=$taskBits.Length}
        $taskGraphics.Dispose()
        $taskBitmap.Dispose()
        $taskVector.Dispose()
        $taskStream.Dispose()
        Write-Output ('rendered=' + $taskIndex)
    }
    $taskHasher = [Security.Cryptography.SHA256]::Create()
    try { $taskDocHash = ([BitConverter]::ToString($taskHasher.ComputeHash([IO.File]::ReadAllBytes($taskDoc)))).Replace('-', '').ToLowerInvariant() } finally { $taskHasher.Dispose() }
    [PSCustomObject]@{status='rendered';method='Microsoft Word Page.EnhMetaFileBits with GDI+ rasterization';dpi=150;pages=$taskDetails;docxSha256=$taskDocHash} | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $taskOut 'render_receipt.json') -Encoding UTF8
} finally {
    if ($null -ne $taskOpened) {
        $taskOpened.Close(0)
        [void][Runtime.InteropServices.Marshal]::ReleaseComObject($taskOpened)
    }
    if ($taskInitialDocs -eq 0) { $taskWord.Quit() }
    [void][Runtime.InteropServices.Marshal]::ReleaseComObject($taskWord)
}
