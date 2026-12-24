"""Experiment 4: DANDI Archive access check.

Records, as a dated artefact, whether the DANDI Archive was reachable from the
execution environment and whether an NWB asset could be opened. The paper cites
this file rather than asserting that the archive path works: a loader that has
never been executed against the archive is documented as such.
"""

from __future__ import annotations

import json
import socket
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

warnings.filterwarnings("ignore")

from neuroinfer.sorting import DandiAccessError, list_dandiset_assets

DANDISETS = ("000409", "000053")
RESULTS = Path(__file__).resolve().parents[1] / "results"
HOSTS = ("api.dandiarchive.org", "dandiarchive.s3.amazonaws.com")


def main() -> dict:
    out: dict = {
        "experiment": "exp4_dandi_access",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "dns": {},
        "api": {},
    }

    for host in HOSTS:
        try:
            t0 = time.perf_counter()
            socket.getaddrinfo(host, 443)
            out["dns"][host] = {"resolved": True, "seconds": time.perf_counter() - t0}
        except Exception as exc:  # noqa: BLE001 - any failure is itself the result
            out["dns"][host] = {"resolved": False, "error": f"{type(exc).__name__}: {exc}"}

    for dandiset in DANDISETS:
        try:
            assets = list_dandiset_assets(dandiset, limit=5)
            out["api"][dandiset] = {"reachable": True, "n_assets_listed": len(assets),
                                     "assets": assets}
            print(f"{dandiset}: {len(assets)} assets listed", flush=True)
        except DandiAccessError as exc:
            out["api"][dandiset] = {"reachable": False, "error": str(exc)[:400]}
            print(f"{dandiset}: unreachable - {str(exc)[:160]}", flush=True)

    out["any_reachable"] = any(v.get("reachable") for v in out["api"].values())
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "exp4_dandi_access.json"
    path.write_text(json.dumps(out, indent=2, default=str))
    print(f"wrote {path}", flush=True)
    return out


if __name__ == "__main__":
    main()
