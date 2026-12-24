; Inno Setup 6 Script for jelSI (jel Synaptic Intelligence) Windows Setup Wizard
#define MyAppName "jelSI"
#ifndef MyAppVersion
#define MyAppVersion "1.3.0"
#endif
#define MyAppPublisher "jelSI"
#define MyAppExeName "jelSI.exe"

[Setup]
AppId={{7E8D4F51-6D93-4F24-9A2B-1C0A6F5E9410}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={localappdata}\Programs\{#MyAppName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=..\dist\releases\v{#MyAppVersion}
OutputBaseFilename=jelSI-{#MyAppVersion}-windows-x64-Setup
SetupIconFile=..\assets\jellm.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
Compression=lzma2/normal
SolidCompression=yes
WizardStyle=modern

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a &Desktop icon for jelSI"; GroupDescription: "Additional shortcuts:"

[Files]
Source: "..\dist\jelSI\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\_internal\assets\jellm.ico"; Comment: "Launch jelSI - jel Synaptic Intelligence"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\_internal\assets\jellm.ico"; Comment: "Launch jelSI - jel Synaptic Intelligence"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "Launch jelSI now"; Flags: nowait postinstall skipifsilent
