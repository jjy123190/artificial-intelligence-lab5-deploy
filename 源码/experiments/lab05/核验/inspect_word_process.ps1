Get-CimInstance Win32_Process | Where-Object { $_.Name -in @('WINWORD.EXE','powershell.exe') } | Select-Object ProcessId,ParentProcessId,CreationDate,CommandLine | ConvertTo-Json -Compress
