"""
main.py

Entry point for data_explorer.

Usage:
    python main.py
    python main.py path/to/settings.xml
    python main.py path/to/recording.edf
"""
import os
import sys
from pathlib import Path

# Wayland's QDockWidget grab is broken in Qt6 (QTBUG-129362 and
# related): floating dock widgets cannot be dragged under native
# Wayland. Run under XWayland on Linux to restore drag behavior.
# Guarded to Linux only -- on Windows and macOS the default platform
# plugin is already correct, and forcing "xcb" there would fail with
# "Could not find the Qt platform plugin xcb".
if sys.platform.startswith("linux"):
    os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

from PyQt6.QtWidgets import QApplication

from gui.main_window import MainWindow


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("data_explorer")

    window = MainWindow()
    window.show()

    if len(sys.argv) > 1:
        settings_path = Path(sys.argv[1])
        if not settings_path.exists():
            print(f"Warning: {settings_path} does not exist, skipping auto-load.")
        elif settings_path.suffix.lower() == ".edf":
            window.load_eeg_file(settings_path)
        else:
            window.load_settings_file(settings_path)

    sys.exit(app.exec())


if __name__ == "__main__":
    main()