Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")
launcherDir = fso.GetParentFolderName(WScript.ScriptFullName)
projectRoot = fso.GetParentFolderName(launcherDir)
shell.CurrentDirectory = projectRoot
shell.Run "C:\Python313\pythonw.exe """ & projectRoot & "\run_jellm.py""", 0, False
