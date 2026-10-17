import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from windows_launcher import build_launcher


@unittest.skipUnless(sys.platform == "win32", "Windows launcher")
class WindowsLauncherTests(unittest.TestCase):
    def test_real_executable_forwards_unicode_spaces_and_quotes_from_another_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "中文 source folder"
            directory.mkdir()
            script = directory / "probe.py"
            output = directory / "result.json"
            script.write_text(
                "import json, os, sys\nfrom pathlib import Path\n"
                "Path(__file__).with_name('result.json').write_text("
                "json.dumps({'args': sys.argv[1:], 'cwd': os.getcwd()}), encoding='utf-8')\n",
                encoding="utf-8",
            )
            target = build_launcher(
                Path(sys.executable).with_name("pythonw.exe"), script, directory / "hdfviewer.exe"
            )
            self.assertTrue(target.is_file())
            args = [str(directory / "数据 & sample.HDF"), 'a"b', "C:\\trailing space\\", ""]
            subprocess.run([str(target), *args], cwd=temporary, timeout=10, check=True)
            deadline = time.monotonic() + 10
            while not output.exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertTrue(output.exists(), "The launcher did not start the Python probe")
            result = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(result["args"], args)
            self.assertEqual(Path(result["cwd"]), directory)

    def test_missing_source_fails_before_compilation(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            with self.assertRaisesRegex(OSError, "Cannot find"):
                build_launcher(path / "missing.exe", path / "missing.py", path / "output.exe")
            self.assertFalse((path / "output.exe").exists())

    def test_missing_compiler_explains_packaged_alternative(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            script = path / "main.py"
            script.write_text("", encoding="utf-8")
            with patch.dict(os.environ, WINDIR=str(path / "no-windows")):
                with self.assertRaisesRegex(OSError, "packaged hdfviewer.exe"):
                    build_launcher(Path(sys.executable), script, path / "output.exe")


if __name__ == "__main__":
    unittest.main()
