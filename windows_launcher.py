"""Build a distinct Windows application identity for a source checkout.

The Windows Open With UI can reduce a Python command with script arguments to
Applications\\pythonw.exe. A dedicated executable keeps the script argument
inside the launcher instead of relying on the user's selected ProgID.
"""

import os
import subprocess
import tempfile
from pathlib import Path

from i18n import msg

ICON_PATH = Path(__file__).resolve().parent / "assets" / "hdfviewer.ico"

_SOURCE = r"""
using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Text;
using System.Windows.Forms;

[assembly: AssemblyTitle("hdfviewer")]
[assembly: AssemblyProduct("hdfviewer")]
[assembly: AssemblyDescription("HDF Viewer/Editor source launcher")]

internal static class HdfViewerLauncher
{
    private static bool UseEnglish()
    {
        try
        {
            string path = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                "hdfviewer", "settings.json");
            var settings = new System.Web.Script.Serialization.JavaScriptSerializer()
                .Deserialize<System.Collections.Generic.Dictionary<string, object>>(File.ReadAllText(path));
            return settings.ContainsKey("language") && "en".Equals(settings["language"]);
        }
        catch { return false; }
    }

    private static string Quote(string value)
    {
        var output = new StringBuilder("\"");
        int slashes = 0;
        foreach (char ch in value)
        {
            if (ch == '\\') { slashes++; continue; }
            if (ch == '"')
                output.Append('\\', slashes * 2 + 1);
            else
                output.Append('\\', slashes);
            output.Append(ch);
            slashes = 0;
        }
        output.Append('\\', slashes * 2);
        return output.Append('"').ToString();
    }

    [STAThread]
    private static int Main(string[] args)
    {
        bool english = UseEnglish();
        try
        {
            string python = @"@@PYTHON@@";
            string script = @"@@SCRIPT@@";
            if (!File.Exists(python) || !File.Exists(script))
                throw new FileNotFoundException(
                    english ?
                    "The Python environment or main.py has moved. " +
                    "Run hdfviewer from its new location and register it again." :
                    "Python 环境或 main.py 已移动。请从新位置运行 hdfviewer 并重新注册文件关联。");
            var arguments = new StringBuilder(Quote(script));
            foreach (string arg in args)
                arguments.Append(" ").Append(Quote(arg));
            Process.Start(new ProcessStartInfo {
                FileName = python,
                Arguments = arguments.ToString(),
                WorkingDirectory = Path.GetDirectoryName(script),
                UseShellExecute = false,
                CreateNoWindow = true
            });
            return 0;
        }
        catch (Exception error)
        {
            MessageBox.Show(error.Message, english ? "hdfviewer launch failed" : "hdfviewer 启动失败",
                MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }
}
"""


def build_launcher(python, script, target):
    """Compile with the Windows .NET Framework compiler; no downloads or elevation."""
    python, script, target = Path(python), Path(script), Path(target)
    if not python.is_file() or not script.is_file():
        raise OSError(msg("Cannot find pythonw.exe or main.py for this installation."))
    windows = Path(os.environ.get("WINDIR", r"C:\Windows"))
    candidates = [
        windows / "Microsoft.NET" / framework / "v4.0.30319" / "csc.exe"
        for framework in ("Framework64", "Framework")
    ]
    compiler = next((path for path in candidates if path.is_file()), None)
    if compiler is None:
        raise OSError(
            msg(
                "The Windows .NET Framework compiler is unavailable. Use the packaged hdfviewer.exe to register the default application."
            )
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
        source = Path(temporary) / "launcher.cs"
        executable = Path(temporary) / "hdfviewer.exe"
        source.write_text(
            _SOURCE.replace("@@PYTHON@@", str(python.resolve()).replace('"', '""')).replace(
                "@@SCRIPT@@", str(script.resolve()).replace('"', '""')
            ),
            encoding="utf-8-sig",
        )
        result = subprocess.run(
            [
                str(compiler),
                "/nologo",
                "/target:winexe",
                "/win32icon:" + str(ICON_PATH),
                "/reference:System.Windows.Forms.dll",
                "/reference:System.Web.Extensions.dll",
                "/out:" + str(executable),
                str(source),
            ],
            capture_output=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
            timeout=60,
            check=False,
        )
        if result.returncode != 0:
            details = (result.stdout + result.stderr).decode(errors="replace")
            raise OSError(msg("Cannot build the hdfviewer launcher:\n{0}", details))
        os.replace(executable, target)
    return target.resolve()
