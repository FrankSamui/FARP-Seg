#define AppVersion "0.1.0"
#ifndef AppBuildDir
  #define AppBuildDir "..\dist\FARP-Seg"
#endif
[Setup]
AppId={{957064A9-0316-488A-B70F-7F70B2077492}
AppName=FARP-Seg
AppVersion={#AppVersion}
AppPublisher=FARP-Seg
AppPublisherURL=https://github.com/FrankSamui/FARP-Seg
DefaultDirName={localappdata}\Programs\FARP-Seg
DefaultGroupName=FARP-Seg
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\release-assets
#ifdef SplitSetup
DiskSpanning=yes
DiskSliceSize=94371840
SlicesPerDisk=1
OutputBaseFilename=FARP-Seg-{#AppVersion}-windows-x86_64-setup-parts
#else
OutputBaseFilename=FARP-Seg-{#AppVersion}-windows-x86_64-setup
#endif
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
UninstallDisplayIcon={app}\FARP-Seg.exe
LanguageDetectionMethod=none
DisableProgramGroupPage=yes
LicenseFile=..\LICENSE
[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
#if FileExists(AddBackslash(CompilerPath) + "Languages\ChineseSimplified.isl")
Name: "chinesesimplified"; MessagesFile: "compiler:Languages\ChineseSimplified.isl"
#endif
[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; Flags: unchecked
[Files]
Source: "..\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#AppBuildDir}\*"; DestDir: "{app}"; Excludes: "*.pyc,*.pyo"; Flags: ignoreversion recursesubdirs createallsubdirs
[Icons]
Name: "{group}\FARP-Seg"; Filename: "{app}\FARP-Seg.exe"
Name: "{autodesktop}\FARP-Seg"; Filename: "{app}\FARP-Seg.exe"; Tasks: desktopicon
[Run]
Filename: "{app}\FARP-Seg.exe"; Description: "{cm:LaunchProgram,FARP-Seg}"; Flags: nowait postinstall skipifsilent
