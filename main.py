"""
main.py
========
Entry point for the Differential Protection Simulator.
Allows running from project root with:
    streamlit run main.py
"""
import os
import sys

# Ensure project root is on the Python path
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

# Execute the app module (this is what `streamlit run` triggers)
exec(open(os.path.join(HERE, "ui", "app.py"), encoding="utf-8").read(),
     {"__name__": "__main__", "__file__": os.path.join(HERE, "ui", "app.py")})
