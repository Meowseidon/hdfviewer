"""HDF Viewer/Editor - Entry point."""

import sys
import os

# Ensure dependencies are available
missing = []
try:
    import h5py  # noqa: F401
except ImportError:
    missing.append("h5py")
try:
    import tksheet  # noqa: F401
except ImportError:
    missing.append("tksheet")
try:
    import numpy  # noqa: F401
except ImportError:
    missing.append("numpy")
try:
    import tkinter  # noqa: F401
except ImportError:
    missing.append("tkinter")

if missing:
    print(f"Missing dependencies: {', '.join(missing)}")
    print("Install with: pip install " + " ".join(missing))
    sys.exit(1)

from app import App


def main():
    app = App()

    # If an HDF file is dropped onto the script, open it
    if len(sys.argv) > 1:
        path = sys.argv[1]
        if os.path.isfile(path):
            app._open_file(path)

    app.run()


if __name__ == "__main__":
    main()
