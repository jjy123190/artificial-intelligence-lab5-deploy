$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
$taskDoc = Join-Path $taskRoot '低资源语言RAG课程实验报告.docx'
$taskPdf = Join-Path $PSScriptRoot 'report_word_20261222.pdf'
Write-Output 'stage:create_word'
$taskWord = New-Object -ComObject Word.Application
$taskInitialDocs = $taskWord.Documents.Count
$taskOpened = $null
try {
    $taskWord.Visible = $false
    $taskWord.DisplayAlerts = 0
    $taskWord.AutomationSecurity = 3
    Write-Output ('stage:open;initial_docs=' + $taskInitialDocs)
    $taskOpened = $taskWord.Documents.Open($taskDoc, $false, $true)
    Write-Output 'stage:opened'
    Write-Output 'stage:repaginate'
    $taskOpened.Repaginate()
    Write-Output 'stage:repaginated'
    Write-Output 'stage:fields'
    $taskOpened.Fields.Update() | Out-Null
    Write-Output 'stage:fields_done'
    $taskPages = $taskOpened.ComputeStatistics(2)
    Write-Output ('stage:export;pages=' + $taskPages)
    $taskOpened.ExportAsFixedFormat($taskPdf, 17, $false, 0, 0, 1, 1, 0, $false, $false, 0, $false, $false, $false)
    Write-Output 'stage:exported'
    [PSCustomObject]@{status='exported';pages=$taskPages;pdf=$taskPdf} | ConvertTo-Json -Compress
} finally {
    if ($null -ne $taskOpened) {
        $taskOpened.Close(0)
        [void][Runtime.InteropServices.Marshal]::ReleaseComObject($taskOpened)
    }
    if ($taskInitialDocs -eq 0) { $taskWord.Quit() }
    [void][Runtime.InteropServices.Marshal]::ReleaseComObject($taskWord)
}
