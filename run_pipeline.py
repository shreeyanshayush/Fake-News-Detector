"""
Runs the fetch -> classify pipeline end to end: pulls fresh articles from
News API, then classifies whatever's unlabeled. Meant to be triggered on a
schedule (e.g. Windows Task Scheduler) as well as run manually.

Every run is logged to logs/pipeline.log with timestamps, so you can check
whether a scheduled run actually worked without having to watch it live.

Usage:
    python run_pipeline.py
    python run_pipeline.py --query "climate change" --page-size 50
    python run_pipeline.py --top-headlines --country us
"""
import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).parent
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)
LOG_PATH = LOG_DIR / "pipeline.log"


def log(message: str):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] {message}"
    print(line)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_step(name: str, args: list) -> bool:
    """Runs a script as a subprocess, logs its output, returns True on success."""
    log(f"--- Starting: {name} ---")
    result = subprocess.run(
        [sys.executable] + args,
        cwd=BASE_DIR,
        capture_output=True,
        text=True,
    )
    if result.stdout.strip():
        for line in result.stdout.strip().splitlines():
            log(f"[{name}] {line}")
    if result.returncode != 0:
        log(f"--- FAILED: {name} (exit code {result.returncode}) ---")
        if result.stderr.strip():
            for line in result.stderr.strip().splitlines()[-15:]:  # last 15 lines is usually enough
                log(f"[{name}][stderr] {line}")
        return False
    log(f"--- Finished: {name} ---")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", default=None, help="Search term for fetch_news.py's /everything endpoint")
    parser.add_argument("--top-headlines", action="store_true")
    parser.add_argument("--country", default="us")
    parser.add_argument("--page-size", type=int, default=50)
    args = parser.parse_args()

    log("=" * 60)
    log("Pipeline run starting")

    fetch_args = ["fetch_news.py", "--page-size", str(args.page_size)]
    if args.top_headlines:
        fetch_args += ["--top-headlines", "--country", args.country]
    elif args.query:
        fetch_args += ["--query", args.query]
    else:
        # Sensible default so this works unattended without required flags.
        fetch_args += ["--top-headlines", "--country", args.country]

    fetch_ok = run_step("fetch_news.py", fetch_args)
    if not fetch_ok:
        log("Skipping predict.py since fetch_news.py failed.")
        log("Pipeline run ended with errors.\n")
        sys.exit(1)

    predict_ok = run_step("predict.py", ["predict.py"])
    if not predict_ok:
        log("Pipeline run ended with errors.\n")
        sys.exit(1)

    log("Pipeline run completed successfully.\n")


if __name__ == "__main__":
    main()
