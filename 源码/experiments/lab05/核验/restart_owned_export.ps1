$ErrorActionPreference='Stop'
$workers=@(Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'powershell.exe' -and $_.CommandLine -like '*-File F:\人工智能\课程作业交付_20261219\核验\export_report_word.ps1' })
if ($workers.Count -ne 1) { throw 'Expected one owned export worker.' }
$worker=$workers[0]
$owned=@(Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'WINWORD.EXE' -and $_.CommandLine -like '*/Automation -Embedding*' -and [math]::Abs(($_.CreationDate-$worker.CreationDate).TotalSeconds) -lt 3 })
if ($owned.Count -ne 1) { throw 'Word ownership is ambiguous.' }
Stop-Process -Id $owned[0].ProcessId -Force
Stop-Process -Id $worker.ProcessId -Force -ErrorAction SilentlyContinue
Write-Output 'Stopped only the report export worker and its newly created automation Word.'
