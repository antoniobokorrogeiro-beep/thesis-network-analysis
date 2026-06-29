"""
Compatibility launcher for the TMFG temporal network pipeline.

The thesis analysis now uses TMFG-filtered return and partial-correlation
networks rather than minimum spanning trees. Keep this file so older commands that call
temporal_sp500_mst.py still run, but route them to temporal_sp500_tmfg.py.
"""

from __future__ import annotations

from temporal_sp500_tmfg import main


if __name__ == "__main__":
    main()
