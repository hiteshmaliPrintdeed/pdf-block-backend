"""S3 object storage (MinIO in dev, real S3 in prod) with presigned upload/download.

The presigned contract here is the same one graphx's processing worker already uses, so moving
this into graphx is a drop-in: the API mints presigned PUT/GET, the worker reads input and writes
outputs through those URLs only — it never needs S3 credentials or a database.
"""

from __future__ import annotations

import io
from functools import lru_cache

import boto3
from botocore.client import Config

from .config import get_settings


def _client(endpoint: str):
    s = get_settings()
    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        region_name=s.s3_region,
        aws_access_key_id=s.s3_access_key,
        aws_secret_access_key=s.s3_secret_key,
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
    )


@lru_cache
def _internal():
    return _client(get_settings().s3_endpoint)


@lru_cache
def _public():
    # Presigned URLs the browser/worker open must use the externally reachable endpoint.
    return _client(get_settings().s3_public_endpoint)


def ensure_bucket() -> None:
    s = get_settings()
    c = _internal()
    existing = {b["Name"] for b in c.list_buckets().get("Buckets", [])}
    if s.s3_bucket not in existing:
        c.create_bucket(Bucket=s.s3_bucket)


def put_bytes(key: str, data: bytes, content_type: str = "application/octet-stream") -> None:
    _internal().put_object(
        Bucket=get_settings().s3_bucket, Key=key, Body=data, ContentType=content_type
    )


def get_bytes(key: str) -> bytes:
    obj = _internal().get_object(Bucket=get_settings().s3_bucket, Key=key)
    return obj["Body"].read()


def download_to(key: str, fileobj: io.BufferedWriter) -> None:
    _internal().download_fileobj(get_settings().s3_bucket, key, fileobj)


def exists(key: str) -> bool:
    try:
        _internal().head_object(Bucket=get_settings().s3_bucket, Key=key)
        return True
    except Exception:
        return False


def presigned_put(key: str, content_type: str | None = None) -> str:
    s = get_settings()
    params = {"Bucket": s.s3_bucket, "Key": key}
    if content_type:
        params["ContentType"] = content_type
    return _public().generate_presigned_url(
        "put_object", Params=params, ExpiresIn=s.presign_ttl_seconds
    )


def presigned_get(key: str) -> str:
    s = get_settings()
    return _public().generate_presigned_url(
        "get_object", Params={"Bucket": s.s3_bucket, "Key": key}, ExpiresIn=s.presign_ttl_seconds
    )
