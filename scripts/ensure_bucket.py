"""Create the MinIO/S3 bucket on first run:  python scripts/ensure_bucket.py"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from pdfblock import storage  # noqa: E402

storage.ensure_bucket()
print("bucket ready:", storage.get_settings().s3_bucket)
