"""Run the API server: `python -m api.serve` (what the Docker image runs).

The same as `uvicorn api.main:app`, except that every line uvicorn writes,
from the parent process too, is in S3VAH_LOG_FORMAT, and that it empties
PROMETHEUS_MULTIPROC_DIR first, so worker metrics from an earlier run don't
carry over. HOST and PORT set the address (default 0.0.0.0:8000);
WEB_CONCURRENCY sets the number of workers, as for uvicorn.
"""

import os
import shutil

import uvicorn

from vectorstore import logs


def _empty_metrics_dir() -> None:
    directory = os.environ.get("PROMETHEUS_MULTIPROC_DIR")
    if directory:
        shutil.rmtree(directory, ignore_errors=True)
        os.makedirs(directory, exist_ok=True)


def main() -> None:
    logs.configure()
    _empty_metrics_dir()
    uvicorn.run(
        "api.main:app",
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "8000")),
        log_config=None,  # keep ours; workers configure the same at import
        access_log=False,  # api.access replaces it
    )


if __name__ == "__main__":
    main()
