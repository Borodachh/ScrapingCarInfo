"""S3/MinIO sync script for data directory.

Usage:
    python scripts/sync_s3.py upload
    python scripts/sync_s3.py download
    python scripts/sync_s3.py upload --prefix raw/nhtsa

Configuration via .env:
    S3_ENDPOINT_URL  — MinIO/S3 endpoint (optional, for MinIO)
    S3_ACCESS_KEY    — access key
    S3_SECRET_KEY    — secret key
    S3_BUCKET        — bucket name
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DATA_DIR = Path(os.getenv("DATA_DIR", "data"))


def get_s3_client():  # type: ignore[no-untyped-def]
    """Create boto3 S3 client from env vars."""
    try:
        import boto3
    except ImportError as e:
        raise SystemExit("boto3 not installed. Run: uv sync --extra s3") from e

    kwargs: dict[str, str] = {}
    endpoint = os.getenv("S3_ENDPOINT_URL")
    if endpoint:
        kwargs["endpoint_url"] = endpoint

    return boto3.client(
        "s3",
        aws_access_key_id=os.getenv("S3_ACCESS_KEY", ""),
        aws_secret_access_key=os.getenv("S3_SECRET_KEY", ""),
        **kwargs,
    )


def upload(bucket: str, prefix: str = "", data_dir: Path = DATA_DIR) -> None:
    """Upload data/ directory to S3."""
    client = get_s3_client()
    files = list(data_dir.rglob("*"))
    files = [f for f in files if f.is_file() and not f.name.startswith(".")]

    uploaded = 0
    for file_path in files:
        relative = file_path.relative_to(data_dir)
        s3_key = f"{prefix}/{relative}" if prefix else str(relative)
        s3_key = s3_key.replace("\\", "/")

        print(f"  Uploading {relative} -> s3://{bucket}/{s3_key}")
        client.upload_file(str(file_path), bucket, s3_key)
        uploaded += 1

    print(f"\nUploaded {uploaded} files to s3://{bucket}/{prefix}")


def download(bucket: str, prefix: str = "", data_dir: Path = DATA_DIR) -> None:
    """Download from S3 to data/ directory."""
    client = get_s3_client()

    paginator = client.get_paginator("list_objects_v2")
    page_kwargs: dict[str, str] = {"Bucket": bucket}
    if prefix:
        page_kwargs["Prefix"] = prefix

    downloaded = 0
    for page in paginator.paginate(**page_kwargs):
        for obj in page.get("Contents", []):
            s3_key: str = obj["Key"]
            if prefix:
                relative = s3_key[len(prefix):].lstrip("/")
            else:
                relative = s3_key

            local_path = data_dir / relative
            local_path.parent.mkdir(parents=True, exist_ok=True)

            print(f"  Downloading s3://{bucket}/{s3_key} -> {local_path}")
            client.download_file(bucket, s3_key, str(local_path))
            downloaded += 1

    print(f"\nDownloaded {downloaded} files to {data_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync data/ with S3/MinIO")
    parser.add_argument("action", choices=["upload", "download"], help="Sync direction")
    parser.add_argument("--bucket", default=os.getenv("S3_BUCKET", "auto-failure-dataset"), help="S3 bucket name")
    parser.add_argument("--prefix", default="", help="S3 key prefix (e.g. 'raw/nhtsa')")
    parser.add_argument("--data-dir", default=str(DATA_DIR), help="Local data directory")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    print(f"Action: {args.action}")
    print(f"Bucket: {args.bucket}")
    print(f"Prefix: {args.prefix or '(root)'}")
    print(f"Data dir: {data_dir}\n")

    if args.action == "upload":
        upload(args.bucket, args.prefix, data_dir)
    elif args.action == "download":
        download(args.bucket, args.prefix, data_dir)


if __name__ == "__main__":
    main()
