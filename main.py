"""HDF Viewer/Editor - Entry point."""

import importlib.util
import os
import sys

from i18n import load_language, msg, render

# Ensure dependencies are available
required_packages = ("h5py", "numpy", "tksheet", "tkinterdnd2")
missing = [name for name in required_packages if importlib.util.find_spec(name) is None]

if missing:
    print(render(msg("Missing dependencies: {0}", ", ".join(missing))))
    print(render(msg("Install with: python -m pip install -r requirements.txt")))
    sys.exit(1)

if importlib.util.find_spec("tkinter") is None:
    print(render(msg("Missing dependency: tkinter")))
    print(render(msg("Reinstall Python with Tcl/Tk support enabled.")))
    sys.exit(1)


def main():
    from app import App

    load_language()
    app = App()

    # If an HDF file is dropped onto the script, open it
    if len(sys.argv) > 1:
        path = sys.argv[1]
        if os.path.isfile(path):
            app._open_file(path)

    app.run()


if __name__ == "__main__":
    main()
