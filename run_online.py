"""Run the unchanged official generator, then the full Task 5 ablation.

Example: python run_online.py --env-file /path/to/an/existing/.env
API credentials stay in environment variables and are never printed or copied.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from dotenv import load_dotenv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--data-folder", default="public_test")
    parser.add_argument("--skip-ablation", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    env_file = Path(args.env_file).resolve()
    data = Path(args.data_folder).resolve()
    load_dotenv(env_file, override=False)
    if not os.environ.get("DEEPSEEK_API_KEY"):
        parser.error("Set DEEPSEEK_API_KEY or pass --env-file pointing to your private .env file.")
    output = root / "results.csv"
    started = time.perf_counter()
    subprocess.run([sys.executable, str(root / "hw4.py"), "--data-folder", str(data),
                    "--output", str(output)], cwd=root, check=True)
    elapsed = time.perf_counter() - started
    with output.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    failures = [row["id"] for row in rows if not row.get("answer", "").strip()]
    if not rows or failures:
        raise SystemExit("Official generation did not complete successfully. Empty answers: "
                         + ", ".join(failures) + ". Check network/model access before submission.")
    if elapsed > 30 * 60:
        raise SystemExit("Official evaluation exceeded the 30-minute limit.")
    (root / "evaluation").mkdir(exist_ok=True)
    (root / "evaluation" / "official_run.json").write_text(json.dumps({
        "completed": True, "seconds": elapsed, "rows": len(rows),
        "within_30_minutes": True,
        "hw4_sha256": hashlib.sha256((root / "hw4.py").read_bytes()).hexdigest(),
    }, indent=2) + "\n")
    print("Official results.csv generated with non-empty responses for every question.")
    if not args.skip_ablation:
        subprocess.run([sys.executable, str(root / "ablation.py"), "--data-folder", str(data),
                        "--output", str(root / "evaluation" / "ablation_online"), "--resume"],
                       cwd=root, check=True)
        metrics = [json.loads(path.read_text()) for path in
                   (root / "evaluation" / "ablation_online").glob("*/metrics.json")]
        subprocess.run([sys.executable, str(root / "refresh_report.py"),
                        "--data-folder", str(data)], cwd=root, check=True)
        if any(item.get("generator_errors") or item.get("pending_answer_ids") for item in metrics):
            raise SystemExit("Some ablation generator calls failed. See generation_errors in metrics.json; "
                             "rerun with connectivity restored before using the accuracy table.")
        print("README updated from the completed evaluation and ablation results.")


if __name__ == "__main__":
    main()
