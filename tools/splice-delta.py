#!/usr/bin/env python3
"""splice-delta.py — build an alternate-weights checkpoint from the base
checkpoint plus ONLY the tensors the build actually edits.

WHY. An abliterated build is the base checkpoint with an edit in a small set
of tensors. That edit happens to live across many shard FILES, so the naive
route ("download the other build") pulls every shard that contains even one
edited tensor. The tensors themselves are a tiny fraction of that. This tool
takes the base checkpoint you already have, fetches exactly those tensors'
byte ranges — and each differing shard's small header — from the publisher's
shard files (HTTP range requests; no whole shard is downloaded), writes them
into copies of the base shards, verifies EVERY rebuilt shard against the
publisher's published SHA-256, and (by default) hash-checks the base's shards
that will be hard-linked against the base's own published manifest — so a
damaged or mixed-revision local base is refused, not linked. An incomplete or
wrong tensor list fails closed: the output never silently diverges from the
publisher's build. The metadata files are the cheap check, so they come
first: each one the splice will copy is checked against the build's published
digest, and a copy that is not the build's own file stops the run before a
single shard is rebuilt (a file the listing carries no digest for is copied,
with a note). How many shards
differ and how large the edit is for the build shipped here is stated in the
manifest's "note".

WHAT IT DOES NOT DO. It does not boot, start, stop or switch anything, and it
never writes into the base checkpoint directory. The output is a sibling
directory: hard links to the base's identical shards (zero extra bytes), the
rebuilt shards, copies of the metadata files, and a provenance marker. It
hosts and redistributes no weight bytes: every edited tensor is fetched from
the publisher by the person running the tool.

USAGE
    python3 splice-delta.py --base-dir /path/to/base-checkpoint \
        --manifest tools/abliterated-delta-<build>.json \
        [--dest-dir /path/to/output] [--workers 4] [--only-shards a,b,...] \
        [--token-file ~/.cache/huggingface/token]

REQUIREMENTS. Python 3.8+ (standard library only), network access to the
model hub, and free disk for the rebuilt shards. Base and build must share
the safetensors layout (same tensor names, shapes, dtypes and data offsets)
— the tool asserts this per shard before writing anything. A base staged
in the hub's cache works as well: its identical shards are hard-linked by the
files they point to, not by their symlinks.

GATED BUILDS. The hub shows anonymous readers a masked SHA-256 column for a
gated repository and refuses its byte ranges. A masked digest is never
compared: the tool stops and asks for a token. Pass the file the hub's own
CLI writes at login (`hf auth login`) with --token-file, or set HF_TOKEN.
The token is sent to huggingface.co only — never to the CDN a download
redirects to, and never to a listing's next-page link that leaves the hub
(the link is not followed at all).

EXIT CODES. 0 success; 2 on a detected validation failure (a failed shard is
deleted before exit). An unexpected filesystem/hub exception may exit 1 with a
traceback.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

UA = {"User-Agent": "splice-delta/1.0 (partial checkpoint assembly)"}
METADATA = ("config.json", "model.safetensors.index.json", "tokenizer.json",
            "tokenizer_config.json")
# copied as well when the build publishes one: a build may change its
# generation defaults, and a splice that dropped the file would serve the
# base's without a word
OPTIONAL_METADATA = ("generation_config.json",)
RETRIES = 5
HUB = "huggingface.co"
MASKED = "*" * 64     # what the hub returns instead of a digest, to anonymous readers of a gated file
AUTH: dict = {}       # the hub read token's header, when one was given (set in main)


def log(msg: str) -> None:
    print(f"[splice] {msg}", flush=True)


def die(msg: str) -> None:
    print(f"[splice] FATAL: {msg}", file=sys.stderr, flush=True)
    sys.exit(2)


# ---------------------------------------------------------------- hub access

def load_auth(path: str) -> dict:
    """The header a gated build needs. `path` is the token file the hub's own
    CLI writes at login; HF_TOKEN is honoured as well. With neither, every
    request is anonymous."""
    tok = ""
    if path:
        tok = Path(path).expanduser().read_text().strip()
    tok = tok or os.environ.get("HF_TOKEN", "").strip()
    if tok and any(c.isspace() for c in tok):
        die("the token file holds more than a token — pass the file the hub "
            "CLI wrote at login")
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def is_masked(value) -> bool:
    return bool(value) and set(value) == {"*"}


def is_sha256(value) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(c in "0123456789abcdef" for c in value))


class HubOnlyAuth(urllib.request.HTTPRedirectHandler):
    """A resolve URL answers with a redirect to a signed CDN URL, and urllib
    would re-send every header there. The token is for the hub alone: it is
    dropped whenever a redirect leaves the hub's host (the Range header, which
    the CDN needs, stays)."""
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlsplit(new.full_url).netloc != \
                urllib.parse.urlsplit(req.full_url).netloc:
            new.headers.pop("Authorization", None)
        return new


OPENER = urllib.request.build_opener(HubOnlyAuth)


def hub_tree(repo: str, revision: str) -> dict:
    """path -> {sha256 (LFS) | git_sha1 (plain), size} for every file. Sent
    through the same opener as the byte ranges, so a redirect that leaves the
    hub drops the token there too. A long listing comes in pages; the next
    page's URL is read from the hub's own Link header, and is followed only
    while it stays on the hub."""
    url = f"https://huggingface.co/api/models/{repo}/tree/{revision}?recursive=1"
    out = {}
    while True:
        req = urllib.request.Request(url, headers={**UA, **AUTH})
        with OPENER.open(req, timeout=120) as r:
            items = json.load(r)
            link = r.headers.get("Link", "") or ""
        for x in items:
            if x.get("type") != "file":
                continue
            lfs = x.get("lfs") or {}
            out[x["path"]] = {
                "sha256": lfs.get("oid"),
                "git_sha1": None if lfs.get("oid") else x.get("oid"),
                "size": x.get("size"),
            }
        nxt = ""
        for part in link.split(","):
            if 'rel="next"' in part:
                nxt = part.split("<", 1)[1].split(">", 1)[0]
        if not nxt:
            return out
        if urllib.parse.urlsplit(nxt).netloc != HUB:
            die("the hub's next-page link for the file listing leaves the hub ("
                f"{urllib.parse.urlsplit(nxt).netloc}) — not followed")
        url = nxt


def fetch_range(url: str, start: int, end: int) -> bytes:
    """Bytes [start, end] inclusive, following the CDN redirect with the
    Range header intact. Retries transient failures with backoff."""
    want = end - start + 1
    headers = {**UA, "Range": f"bytes={start}-{end}"}
    if urllib.parse.urlsplit(url).netloc == HUB:
        headers.update(AUTH)
    last = None
    for attempt in range(RETRIES):
        req = urllib.request.Request(url, headers=headers)
        try:
            with OPENER.open(req, timeout=300) as r:
                if r.status != 206:
                    raise IOError(f"expected 206 Partial Content, got {r.status}")
                data = r.read()
            if len(data) != want:
                raise IOError(f"short read: {len(data)} of {want} bytes")
            return data
        except (urllib.error.URLError, urllib.error.HTTPError, IOError,
                OSError) as exc:
            last = exc
            time.sleep(min(2 ** attempt, 20))
    raise IOError(f"range fetch failed after {RETRIES} tries: {last}")


def git_blob_sha1(data: bytes) -> str:
    h = hashlib.sha1()
    h.update(f"blob {len(data)}\0".encode())
    h.update(data)
    return h.hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ safetensors

def read_header(path: Path) -> tuple[int, dict]:
    with open(path, "rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        raw = f.read(hlen)
    if len(raw) != hlen:
        raise IOError(f"truncated safetensors header in {path}")
    return hlen, json.loads(raw)


def layout(header: dict) -> dict:
    return {k: (v["dtype"], tuple(v["shape"]), tuple(v["data_offsets"]))
            for k, v in header.items() if k != "__metadata__"}


def published_digest_ok(data: bytes, entry: dict):
    """True or False when the build's listing carries a digest to check the
    bytes against (a SHA-256 for a large file, a git id for a small one);
    None when it carries neither."""
    if entry["sha256"]:
        return hashlib.sha256(data).hexdigest() == entry["sha256"]
    if entry["git_sha1"]:
        return git_blob_sha1(data) == entry["git_sha1"]
    return None


def check_metadata(base: Path, build_tree: dict, names: list) -> None:
    """The cheap check, before the expensive work: every file the splice
    copies must already be the build's own published file, or the run stops
    here — with nothing rebuilt and no output directory."""
    for f in names:
        if f not in build_tree:
            die(f"{f}: not found in the build's file list")
        src = base / f
        if not src.is_file():
            die(f"the build publishes {f} and the base directory has no copy "
                "of it — copy it from the build first (nothing was rebuilt)")
        if published_digest_ok(src.read_bytes(), build_tree[f]) is False:
            die(f"{f}: the base copy differs from the build's published file — "
                "copy it from the build first (nothing was rebuilt)")


# --------------------------------------------------------------------- the splice

def splice_shard(base: Path, dest: Path, name: str, build_url: str,
                 edited: set, workers: int) -> str:
    """Rebuild one shard: the build's header + the base's data section with
    the edited tensors' ranges replaced by bytes fetched from the build."""
    hlen_b, hdr_b = read_header(base)
    lay_b = layout(hdr_b)

    # the build's own header (byte-exact, so an added __metadata__ key or a
    # different key order is reproduced rather than guessed)
    first = fetch_range(build_url, 0, 7)
    (hlen_n,) = struct.unpack("<Q", first)
    new_head = first + fetch_range(build_url, 8, 8 + hlen_n - 1)
    lay_n = layout(json.loads(new_head[8:]))
    if lay_b != lay_n:
        raise IOError(
            f"{name}: the build's tensor layout differs from the base "
            "(names/shapes/dtypes/offsets) — an in-place data patch cannot "
            "reproduce it; download the build's shard instead")

    here = sorted(t for t in edited if t in lay_n)
    spans = {t: lay_n[t][2] for t in here}

    def grab(t: str) -> bytes:
        a, b = spans[t]
        return fetch_range(build_url, 8 + hlen_n + a, 8 + hlen_n + b - 1)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        blobs = dict(zip(here, ex.map(grab, here)))

    # inside the destination and under the shard's own name, so the failure
    # cleanup below (and a reader's eye) finds it
    tmp = dest / (name + ".part")
    with open(base, "rb") as src, open(tmp, "wb") as out:
        out.write(new_head)
        src.seek(8 + hlen_b)
        remaining = os.fstat(src.fileno()).st_size - (8 + hlen_b)
        while remaining:
            chunk = src.read(min(1 << 24, remaining))
            if not chunk:
                raise IOError(f"{name}: base shard shorter than its header says")
            out.write(chunk)
            remaining -= len(chunk)
        for t, blob in blobs.items():
            a, b = spans[t]
            out.seek(8 + hlen_n + a)
            out.write(blob)
    return str(tmp)


def main() -> None:
    global AUTH
    ap = argparse.ArgumentParser(
        description="build an alternate-weights checkpoint from the base "
                    "checkpoint plus ONLY the tensors the build edits")
    ap.add_argument("--base-dir", required=True,
                    help="the base checkpoint you already have")
    ap.add_argument("--manifest", required=True,
                    help="the build's tensor manifest (tools/*.json)")
    ap.add_argument("--dest-dir", default="",
                    help="output directory (default: <base>-<build>)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-verify-base", action="store_true",
                    help="do not hash-check the base's identical shards "
                         "before they are hard-linked (the rebuilt shards "
                         "are still verified)")
    ap.add_argument("--only-shards", default="",
                    help="rebuild just these shards and skip links/metadata "
                         "(for proving the mechanism on one shard)")
    ap.add_argument("--token-file", default="",
                    help="a hub read token file, for a gated build (the file "
                         "the hub CLI writes at login); HF_TOKEN is honoured too")
    args = ap.parse_args()

    man = json.loads(Path(args.manifest).read_text())
    repo, rev = man["repo"], man["revision"]
    base_repo, base_rev = man["base_repo"], man["base_revision"]
    edited = set(man["tensors"])
    base = Path(args.base_dir).expanduser()
    dest = Path(args.dest_dir).expanduser() if args.dest_dir else \
        base.parent / f"{base.name}-{man['build']}"
    if not base.is_dir():
        die(f"base checkpoint not found: {base}")
    # the base is read, never written: not as the destination, not around it
    if dest.resolve() == base.resolve() or base.resolve() in dest.resolve().parents:
        die("dest-dir must not be the base directory or a directory inside it")
    AUTH = load_auth(args.token_file)

    log(f"build {repo} @ {rev[:12]} — {len(edited)} edited tensors")
    build_tree = hub_tree(repo, rev)
    base_tree = hub_tree(base_repo, base_rev)
    shards = sorted(p for p in build_tree
                    if p.startswith("model-") and p.endswith(".safetensors"))

    def check(tree: dict, names: list, what: str) -> None:
        """A gated repository answers anonymous readers with a masked digest,
        and a shard with no published SHA-256 cannot be verified. Neither may
        reach a comparison below. (Plain non-LFS files carry a git id instead
        of a SHA-256; they are checked against it later.)"""
        for n in names:
            e = tree.get(n) or {}
            if is_masked(e.get("sha256")) or is_masked(e.get("git_sha1")):
                die(f"the hub returned a masked digest for the {what}'s {n} — "
                    "a gated repository: request access, then pass "
                    "--token-file (nothing was compared, nothing was written)")
        for n in names:
            if n.startswith("model-") and not is_sha256((tree.get(n) or {}).get("sha256")):
                die(f"the {what}'s {n} has no published SHA-256 — it cannot be "
                    "verified; download the build instead")

    meta_files = list(METADATA) + [f for f in OPTIONAL_METADATA if f in build_tree]
    check(build_tree, shards + meta_files, "build")
    check(base_tree, [s for s in shards if s in base_tree] + list(METADATA)
          + [f for f in OPTIONAL_METADATA if f in base_tree], "base")
    absent = [s for s in shards if s not in base_tree]
    if absent:
        die("the build has shards the base does not — different shard layouts "
            f"({', '.join(absent[:3])}{' …' if len(absent) > 3 else ''}); "
            "download the build instead")
    same = [s for s in shards if build_tree[s]["sha256"] == base_tree[s]["sha256"]]
    diff = [s for s in shards if s not in same]
    log(f"{len(diff)} shards differ from the base, {len(same)} are identical")
    only = [s for s in args.only_shards.split(",") if s] or None
    if only:
        meta_files = []      # a proof run rebuilds shards and copies nothing
    else:
        check_metadata(base, build_tree, meta_files)   # before anything is written

    dest.mkdir(parents=True, exist_ok=True)
    done = []
    for name in (only or diff):
        if name not in diff:
            die(f"{name} is not a differing shard (it is hard-linked from the base)")
        src = base / name
        if not src.exists():
            die(f"base is missing {name}")
        t0 = time.time()
        try:
            tmp = splice_shard(src, dest, name,
                               f"https://huggingface.co/{repo}/resolve/{rev}/{name}",
                               edited, args.workers)
        except Exception as exc:  # layout mismatch, truncated file, network…
            for stale in dest.glob(name + "*"):
                stale.unlink(missing_ok=True)
            die(f"{name}: could not be rebuilt ({type(exc).__name__}: {exc}) "
                "— nothing was trusted")
        got = sha256_file(Path(tmp))
        want = build_tree[name]["sha256"]
        if got != want:
            Path(tmp).unlink(missing_ok=True)
            die(f"{name}: SHA-256 MISMATCH after the splice (got {got[:16]}…, "
                f"publisher {want[:16]}…) — the tensor list does not fully "
                "describe this build, or the local base shard is damaged; "
                "nothing was trusted")
        Path(tmp).rename(dest / name)
        log(f"  {name}: rebuilt + SHA-256 verified ({time.time() - t0:.0f} s)")
        done.append(name)

    if only:
        log(f"proof run: {len(done)} shard(s) match the publisher bit for bit")
        return

    for name in same:
        src, dst = base / name, dest / name
        if not src.exists():
            die(f"base is missing {name} (needed to hard-link)")
        if dst.exists():
            if os.path.samefile(src, dst):
                continue
            dst.unlink()
        if not args.skip_verify_base:
            # the link is only as trustworthy as the local file: check it
            # against the base's own published manifest before relying on it
            got = sha256_file(src)
            want = base_tree[name]["sha256"]
            if got != want:
                die(f"{name}: the local base shard does not match the base "
                    f"checkpoint's published SHA-256 (got {got[:16]}…) — the "
                    "base is damaged or a mixed revision; nothing unverified "
                    "was linked")
        os.link(src.resolve(), dst)   # the file itself, should the shard be a symlink
    log(f"  hard-linked {len(same)} identical shards (0 bytes"
        + (", each hash-checked against the base's manifest)"
           if not args.skip_verify_base else ")"))

    for f in meta_files:
        if published_digest_ok((base / f).read_bytes(), build_tree[f]) is None:
            log(f"  note: {f} has no published digest to check against "
                "(copied from the base)")
        shutil.copy2(base / f, dest / f)

    (dest / "_SPLICE_SOURCE.json").write_text(json.dumps({
        "build": man["build"], "repo": repo, "revision": rev,
        "base_repo": base_repo, "base_revision": base_rev,
        "rebuilt_shards": done, "hard_linked_shards": len(same),
        "metadata_files": meta_files,
        "linked_shards_hash_checked": not args.skip_verify_base,
        "edited_tensors": sorted(edited),
        "verification": "every rebuilt shard SHA-256-matched the publisher's "
                        "published manifest before this file was written",
    }, indent=1) + "\n")
    # the last line says what was done, no more: with --skip-verify-base the
    # links were not hash-checked, and it says that
    log(f"done: {dest} — {len(done)} rebuilt, each SHA-256-verified against the "
        f"publisher; {len(same)} hard-linked, "
        + ("each hash-checked against the base's manifest"
           if not args.skip_verify_base else "NOT hash-checked (--skip-verify-base)"))


if __name__ == "__main__":
    main()
