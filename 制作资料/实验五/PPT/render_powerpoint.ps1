param([string]$TaskRoot = 'F:\人工智能\汇报PPT_20261222')
$ErrorActionPreference = 'Stop'
$taskInput = Join-Path $TaskRoot '豪萨语RAG实验汇报.pptx'
$taskPdf = Join-Path $TaskRoot '豪萨语RAG实验汇报.pdf'
$taskPreview = Join-Path $TaskRoot 'PowerPoint预览'
[System.IO.Directory]::CreateDirectory($taskPreview) | Out-Null
$taskApp = New-Object -ComObject PowerPoint.Application
$taskInitialCount = $taskApp.Presentations.Count
$taskPresentation = $null
try {
    $taskPresentation = $taskApp.Presentations.Open($taskInput, -1, 0, 0)
    $taskSlideCount = $taskPresentation.Slides.Count
    if ($taskSlideCount -ne 20) { throw "Unexpected slide count: $taskSlideCount" }
    $taskWarnings = @()
    $taskTextCount = 0
    $taskPictureCount = 0
    foreach ($taskSlide in $taskPresentation.Slides) {
        foreach ($taskShape in $taskSlide.Shapes) {
            if ($taskShape.Type -eq 13) { $taskPictureCount++ }
            if ($taskShape.HasTextFrame -eq -1 -and $taskShape.TextFrame.HasText -eq -1) {
                $taskTextCount++
                $taskFrame = $taskShape.TextFrame2
                $taskRange = $taskFrame.TextRange
                $taskAvailableHeight = $taskShape.Height - $taskFrame.MarginTop - $taskFrame.MarginBottom
                $taskAvailableWidth = $taskShape.Width - $taskFrame.MarginLeft - $taskFrame.MarginRight
                if ($taskRange.BoundHeight -gt $taskAvailableHeight + 2 -or $taskRange.BoundWidth -gt $taskAvailableWidth + 2) {
                    $taskWarnings += [pscustomobject]@{slide=$taskSlide.SlideIndex;text=$taskRange.Text;boundWidth=$taskRange.BoundWidth;availableWidth=$taskAvailableWidth;boundHeight=$taskRange.BoundHeight;availableHeight=$taskAvailableHeight}
                }
            }
        }
    }
    $taskPresentation.Export($taskPreview, 'PNG', 1600, 900)
    $taskPresentation.SaveAs($taskPdf, 32)
    $taskResult = [pscustomobject]@{slides=$taskSlideCount;nativeTextBoxes=$taskTextCount;pictures=$taskPictureCount;pdf=$taskPdf;previewDirectory=$taskPreview;textBoundsWarnings=$taskWarnings}
    $taskResult | ConvertTo-Json -Depth 7 | Set-Content -LiteralPath (Join-Path $TaskRoot 'powerpoint_validation.json') -Encoding UTF8
    $taskResult | ConvertTo-Json -Depth 7
} finally {
    if ($null -ne $taskPresentation) { $taskPresentation.Close() }
    if ($taskInitialCount -eq 0) { $taskApp.Quit() }
    if ($null -ne $taskPresentation) { [System.Runtime.InteropServices.Marshal]::ReleaseComObject($taskPresentation) | Out-Null }
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($taskApp) | Out-Null
}
