#!/usr/bin/env bash
set -e

REPO="${1:?Usage: fetch-source.sh <repo> <directory> <commit>}"
SOURCE="${2:?Source directory required}"
REF="${3:?Exact commit required}"
[[ "$REF" =~ ^[[:xdigit:]]{40}$ ]] || { echo "Invalid commit: $REF" >&2; exit 2; }

if [[ -d "$SOURCE/.git" ]]; then
    [[ "$(git -C "$SOURCE" rev-parse HEAD)" == "$REF" ]] || { echo "Unexpected source revision: $SOURCE" >&2; exit 2; }
    git -C "$SOURCE" diff --quiet HEAD
    echo "Source ready: $SOURCE ($REF)"
    exit 0
fi
[[ ! -e "$SOURCE" ]] || { echo "Source directory already exists: $SOURCE" >&2; exit 2; }
mkdir -p "$SOURCE"
git -C "$SOURCE" init -q
git -C "$SOURCE" remote add origin "$REPO"
git -C "$SOURCE" fetch --depth 1 origin "$REF"
git -C "$SOURCE" checkout --detach FETCH_HEAD
[[ "$(git -C "$SOURCE" rev-parse HEAD)" == "$REF" ]]
