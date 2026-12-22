# Creates the jelLM Desktop Launcher button on Windows (direct pythonw.exe target, no console flash)
$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $ScriptDir

# Regenerate 'jel' icons
python (Join-Path $ProjectRoot "scripts\generate_icon.py")

# Resolve exact pythonw.exe path so Explorer never fails on PATH or VBS restrictions
$PythonW = (Get-Command pythonw.exe -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty Source)
if ([string]::IsNullOrWhiteSpace($PythonW)) {
    $PythonExe = (Get-Command python.exe -ErrorAction Stop | Select-Object -First 1 -ExpandProperty Source)
    $Candidate = Join-Path (Split-Path -Parent $PythonExe) "pythonw.exe"
    if (Test-Path $Candidate) { $PythonW = $Candidate } else { $PythonW = $PythonExe }
}

$Desktop = [Environment]::GetFolderPath("Desktop")
if ([string]::IsNullOrWhiteSpace($Desktop)) {
    $Desktop = Join-Path $env:USERPROFILE "Desktop"
}

# Remove old jeLLM.lnk if present
$OldShortcut = Join-Path $Desktop "jeLLM.lnk"
if (Test-Path $OldShortcut) {
    Remove-Item -Force $OldShortcut
}

$ShortcutPath = Join-Path $Desktop "jelLM.lnk"
$IconPath = Join-Path $ProjectRoot "assets\jellm.ico"
$EntryScript = Join-Path $ProjectRoot "run_jellm.py"

$WshShell = New-Object -ComObject WScript.Shell
$Shortcut = $WshShell.CreateShortcut($ShortcutPath)
$Shortcut.TargetPath = $PythonW
$Shortcut.Arguments = "`"$EntryScript`""
$Shortcut.WorkingDirectory = $ProjectRoot
$Shortcut.IconLocation = "$IconPath,0"
$Shortcut.Description = "Launch jelLM - jel Language Model"
$Shortcut.Save()

Write-Output "Created Windows Desktop button: $ShortcutPath -> $PythonW `"$EntryScript`""
