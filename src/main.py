"""Entry point for the ASL Sign Language Interpreter application."""

import sys
import os

# Ensure the project root is on the Python path so `src.*` imports resolve
# when the script is invoked directly (e.g. `python src/main.py`).
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.gui import SignLanguageApp


def main():
    app = SignLanguageApp()
    app.run()


if __name__ == "__main__":
    main()
