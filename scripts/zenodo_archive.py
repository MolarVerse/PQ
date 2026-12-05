#!/usr/bin/env python3
"""Archive a PQ release as a new version of its Zenodo record."""

import argparse
import json
import os
from pathlib import Path
import re
import sys
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

DEFAULT_RECORD = "14185071"
DRAFT_FIELDS = ("access", "custom_fields", "files", "metadata", "pids")


class Zenodo:
    def __init__(self, base, token):
        self.base = base.rstrip("/")
        self.token = token

    def request(self, method, path, data=None, raw=None):
        headers = {"Authorization": f"Bearer {self.token}"}
        body = None
        if raw is not None:
            headers["Content-Type"] = "application/octet-stream"
            body = raw
        elif data is not None:
            headers["Content-Type"] = "application/json"
            body = json.dumps(data).encode()
        request = Request(self.base + path, data=body, headers=headers, method=method)
        with urlopen(request, timeout=300) as response:
            content = response.read()
        return json.loads(content) if content else None


def archived_versions(zenodo, record):
    versions = {}
    path = f"/records/{record}/versions?size=100&allversions=true"
    while path:
        page = zenodo.request("GET", path)
        for hit in page["hits"]["hits"]:
            versions[hit["metadata"].get("version")] = hit
        following = page.get("links", {}).get("next")
        path = following[len(zenodo.base) :] if following else None
    return versions


def doi_of(record):
    return record.get("doi") or record.get("pids", {}).get("doi", {}).get("identifier")


def upload(zenodo, draft, archive):
    files = f"/records/{draft}/draft/files"
    for entry in zenodo.request("GET", files).get("entries", []):
        zenodo.request("DELETE", f"{files}/{quote(entry['key'])}")
    key = quote(archive.name)
    zenodo.request("POST", files, data=[{"key": archive.name}])
    zenodo.request("PUT", f"{files}/{key}/content", raw=archive.read_bytes())
    zenodo.request("POST", f"{files}/{key}/commit")


def archive_release(zenodo, record, version, date, archive):
    number = version.removeprefix("v")
    existing = archived_versions(zenodo, record).get(number)
    if existing:
        print(f"{version} is already archived: {doi_of(existing)}")
        return doi_of(existing)

    latest = zenodo.request("GET", f"/records/{record}/versions/latest")
    draft = zenodo.request("POST", f"/records/{latest['id']}/versions")
    try:
        body = {field: draft[field] for field in DRAFT_FIELDS if field in draft}
        body["metadata"] = {**draft["metadata"], "version": number, "publication_date": date}
        zenodo.request("PUT", f"/records/{draft['id']}/draft", data=body)
        upload(zenodo, draft["id"], archive)
        published = zenodo.request("POST", f"/records/{draft['id']}/draft/actions/publish")
    except Exception:
        zenodo.request("DELETE", f"/records/{draft['id']}/draft")
        raise
    print(f"Archived {version}: {doi_of(published)}")
    return doi_of(published)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version")
    parser.add_argument("archive", type=Path)
    parser.add_argument("--date", required=True, help="publication date YYYY-MM-DD")
    parser.add_argument("--record", default=DEFAULT_RECORD, help="any record id of the concept")
    args = parser.parse_args()
    if not re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", args.version):
        parser.error("version must use vX.Y.Z")
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", args.date):
        parser.error("date must use YYYY-MM-DD")
    if not re.fullmatch(r"[0-9]+", args.record):
        parser.error("record must be a number")
    token = os.getenv("ZENODO_TOKEN")
    if not token:
        sys.exit("Cannot archive release: ZENODO_TOKEN is not set")
    zenodo = Zenodo(os.getenv("ZENODO_API_URL", "https://zenodo.org/api"), token)
    try:
        archive_release(zenodo, args.record, args.version, args.date, args.archive)
    except HTTPError as error:
        sys.exit(f"Cannot archive release: Zenodo returned HTTP {error.code}")
    except (OSError, KeyError, ValueError) as error:
        sys.exit(f"Cannot archive release: {error}")


if __name__ == "__main__":
    main()
