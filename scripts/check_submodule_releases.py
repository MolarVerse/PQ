#!/usr/bin/env python3
"""Check that mstd and devops are pinned to a released version.

A submodule counts as released when its recorded commit is the commit of a
remote tag named X.Y.Z or vX.Y.Z. Git errors are never reported as "released".

Usage: check_submodule_releases.py [submodule path ...]
Without arguments external/mstd and external/devops are checked.
"""

import re
import subprocess
import sys

DEFAULT_SUBMODULES = ("external/mstd", "external/devops")
RELEASE_TAG = re.compile(r"v?[0-9]+\.[0-9]+\.[0-9]+")


def git(*args):
    return subprocess.check_output(["git", *args], text=True)


def pinned_commit(path):
    fields = git("ls-tree", "HEAD", path).split()
    if len(fields) < 4 or fields[0] != "160000":
        raise ValueError(f"{path} is not a submodule of this commit")
    return fields[2]


def submodule_url(path):
    name = git(
        "config", "--file", ".gitmodules", "--get-regexp", r"^submodule\..*\.path$"
    )
    for line in name.splitlines():
        key, value = line.split(maxsplit=1)
        if value == path:
            return git(
                "config", "--file", ".gitmodules", key.removesuffix(".path") + ".url"
            ).strip()
    raise ValueError(f"{path} is not listed in .gitmodules")


def release_tags(url, commit):
    """Return the release tags of the remote that point to the commit."""
    tags = set()
    for line in git("ls-remote", "--tags", url).splitlines():
        sha, ref = line.split("\t")
        name = ref.removeprefix("refs/tags/").removesuffix("^{}")
        if sha == commit and RELEASE_TAG.fullmatch(name):
            tags.add(name)
    return sorted(tags)


def main(paths):
    failed = False
    for path in paths or DEFAULT_SUBMODULES:
        try:
            commit = pinned_commit(path)
            url = submodule_url(path)
            tags = release_tags(url, commit)
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            sys.exit(f"Cannot check {path}: {error}")
        if tags:
            print(f"{path}: {commit[:12]} is release {', '.join(tags)}")
        else:
            failed = True
            print(
                f"::error::{path} is pinned to {commit[:12]}, which is not a "
                f"released version of {url}. Release it there and point "
                "the submodule to the release tag.",
                file=sys.stderr,
            )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
