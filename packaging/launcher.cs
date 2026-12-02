using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
[assembly: AssemblyTitle("FARP-Seg")]
[assembly: AssemblyProduct("FARP-Seg")]
[assembly: AssemblyFileVersion("0.1.0.0")]
internal static class Launcher {
    [STAThread]
    private static int Main(string[] args) {
        string root=AppDomain.CurrentDomain.BaseDirectory;
        string script=Path.Combine(root,"software","desktop_launcher.py");
        string arguments="\""+script+"\"";
        foreach(string arg in args) arguments+=" \""+arg.Replace("\"","\\\"")+"\"";
        var start=new ProcessStartInfo(Path.Combine(root,"runtime","pythonw.exe"),arguments);
        start.UseShellExecute=false;start.CreateNoWindow=true;start.WorkingDirectory=root;
        start.EnvironmentVariables["FARP_SEG_INSTALLED"]="1";
        using(var process=Process.Start(start)) { process.WaitForExit();return process.ExitCode; }
    }
}
