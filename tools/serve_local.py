"""Run a checkout's server as `python -m <package>.server` does, bound to 127.0.0.1 only, so the
audit's probes never expose it to the network.

Usage (from the checkout's root, with it first on PYTHONPATH): python serve_local.py PACKAGE PORT
PACKAGE is `strokeprint`, or `sigcheck` for the code as it was before the audit.
"""

import importlib
import sys

import uvicorn

server = importlib.import_module(f"{sys.argv[1]}.server")
server.verifier()
uvicorn.run(server.app, host="127.0.0.1", port=int(sys.argv[2]), log_level="warning")
