#!/usr/bin/env python3
"""test_splice_delta.py — synthetic proof of splice-delta.py's eighteen
properties, with no network and no real weights:

  1. a complete tensor list rebuilds the build's shard byte-for-byte,
  2. a build header of a DIFFERENT length (an added __metadata__ key) is
     reproduced — the data section shifts and the patch follows it,
  3. an INCOMPLETE tensor list fails closed: exit 2, no output file left,
  4. a full run links the identical shard and copies the metadata,
  5. a CORRUPTED local base shard is refused before it can be linked — and
     with that check skipped, the tool's last line says the links were not
     hash-checked,
  6. a token is dropped when a download redirect leaves the hub, kept on a
     same-host redirect — the Range header survives both, and the same holds
     through the tool's own opener chain, end to end,
  7. the file listing is anonymous unless a token was configured,
  8. a masked digest (a gated build, no token) is refused, never compared,
  9. a build with shards the base does not have is refused before any write,
  10. a shard with no published SHA-256 is refused — it cannot be verified,
  11. the base directory, or any directory inside it, is refused as the
     destination — before anything is fetched or written,
  12. a byte-range request carries the token for a hub URL only,
  13. the metadata is checked before anything is rebuilt: a base copy that is
     not the build's own file, a file the base directory lacks, a file the
     build's listing lacks — each refused, with no output directory,
  14. the optional generation-defaults file is copied when the build
     publishes one, skipped when it does not, and refused when the base
     directory has no copy of it,
  15. a file listing of several pages is followed on the hub only: a
     next-page link that leaves the hub is not followed, and nothing is
     sent to it,
  16. a write that fails midway — a full disk, say — leaves no partial
     shard behind, inside the destination or beside it,
  17. a build whose tensor layout is not the base's is refused for that
     shard, and nothing is written,
  18. a base staged as symlinks into a blobs directory (the hub's cache
     layout) is linked by the blobs its shards point to, not by the
     symlinks — checked under the rule Linux's link() follows, which
     hard-links a symlink itself.

Run:  python3 tools/test_splice_delta.py     (exit 0 = every check passes)
"""
import contextlib
import email.message
import hashlib
import http.client
import io
import json
import os
import struct
import sys
import tempfile
import urllib.request
from pathlib import Path

sys.dont_write_bytecode = True   # a desk test leaves no __pycache__ beside the tool

import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "splice_delta", Path(__file__).resolve().parent / "splice-delta.py")
sd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sd)

SHARD = "model-00001-of-00002.safetensors"
OTHER = "model-00002-of-00002.safetensors"


def write_safetensors(path: Path, tensors: dict, metadata: bool) -> None:
    header, offset = {}, 0
    for name, blob in tensors.items():
        header[name] = {"dtype": "F8_E4M3", "shape": [len(blob)],
                        "data_offsets": [offset, offset + len(blob)]}
        offset += len(blob)
    if metadata:
        header["__metadata__"] = {"format": "pt"}
    raw = json.dumps(header).encode()
    pad = (-len(raw)) % 8
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw) + pad))
        f.write(raw + b" " * pad)
        for blob in tensors.values():
            f.write(blob)


crashes = []   # every exception that escaped the tool's main(), in order


def run_tool(argv):
    """Run the tool's main() with the given argv; (exit code, stdout, stderr).
    A refusal leaves through SystemExit, which is the tool's own exit code.
    Any other escape — a crash — comes back as exit 1, so that one broken
    property is reported and the rest are still checked."""
    out, err = io.StringIO(), io.StringIO()
    sys.argv = ["splice-delta.py", *argv]
    code = 0
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            sd.main()
    except SystemExit as exc:
        code = exc.code
    except Exception as exc:
        code = 1
        line = f"{type(exc).__name__}: {exc}"
        crashes.append(line)
        err.write(f"[desk] the tool crashed: {line}\n")
    return code, out.getvalue(), err.getvalue()


def capture(fn):
    """Call one of the tool's functions with stderr captured; (its result,
    exit code, stderr). A refusal leaves through SystemExit, caught here."""
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err):
            return fn(), 0, err.getvalue()
    except SystemExit as exc:
        return None, exc.code, err.getvalue()


def main() -> int:
    ok = total = 0

    def judge(label, holds, text):
        """One check: count it, and print its verdict."""
        nonlocal ok, total
        total += 1
        ok += bool(holds)
        print(f"[case {label}] {text} — {'PASS' if holds else 'FAIL'}")

    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        base, build, dest = t / "base", t / "build", t / "out"
        base.mkdir(); build.mkdir()
        n = 4096
        t_a = bytes(i % 256 for i in range(n))             # edited
        t_a2 = bytes((i + 1) % 256 for i in range(n))      # its edited form
        t_b = bytes((255 - i) % 256 for i in range(n))     # edited
        t_b2 = bytes((254 - i) % 256 for i in range(n))    # its edited form
        t_c = bytes((i * 7) % 256 for i in range(n))       # untouched
        # case 1: same header length; case 2: the build adds __metadata__
        for case, meta in ((1, False), (2, True)):
            d = t / f"case{case}"
            b, k, o = d / "base", d / "build", d / "out"
            b.mkdir(parents=True); k.mkdir()
            write_safetensors(b / SHARD, {"a": t_a, "b": t_b, "c": t_c}, False)
            write_safetensors(k / SHARD, {"a": t_a2, "b": t_b2, "c": t_c}, meta)
            base_bytes = (b / SHARD).read_bytes()
            build_bytes = (k / SHARD).read_bytes()
            edited = {"a": t_a2, "b": t_b2}
            same_sha = "0" * 64  # the other shard is identical in both trees

            def fake_tree(repo, revision, _bb=build_bytes, _base=base_bytes):
                mine = _bb if repo == "build" else _base
                return {SHARD: {"sha256": hashlib.sha256(mine).hexdigest(),
                                "git_sha1": None, "size": len(mine)},
                        OTHER: {"sha256": same_sha, "git_sha1": None, "size": 0}}

            def fake_range(url, start, end, _bb=build_bytes):
                return _bb[start:end + 1]

            man = {"build": "synthetic", "repo": "build", "revision": "v",
                   "base_repo": "base", "base_revision": "v0",
                   "tensors": sorted(edited)}
            (d / "man.json").write_text(json.dumps(man))
            orig_tree, orig_range = sd.hub_tree, sd.fetch_range
            sd.hub_tree, sd.fetch_range = fake_tree, fake_range
            try:
                code, _, _ = run_tool(["--base-dir", str(b),
                                       "--manifest", str(d / "man.json"),
                                       "--dest-dir", str(o), "--only-shards", SHARD])
                same = (o / SHARD).read_bytes() == build_bytes
                judge(str(case), same, "rebuilt shard byte-identical to the build"
                      + (" (header shifted by the added __metadata__)" if meta else ""))

                # case 3 (once): an incomplete tensor list must fail closed
                if case == 1:
                    bad = dict(man, tensors=["a"])  # "b" is missing
                    (d / "bad.json").write_text(json.dumps(bad))
                    o2 = d / "out-bad"
                    code, _, _ = run_tool(["--base-dir", str(b),
                                           "--manifest", str(d / "bad.json"),
                                           "--dest-dir", str(o2), "--only-shards", SHARD])
                    leftover = list(o2.glob("*")) if o2.exists() else []
                    fails_closed = code == 2 and not leftover
                    judge("3", fails_closed, f"incomplete tensor list: exit {code}, "
                          f"{len(leftover)} file(s) left behind (fails closed)")

                # case 16 (under both header variants): a write that fails midway — a full disk, say
                # — must leave no partial shard behind, anywhere
                real_open = open

                class Flaky:
                    """A file whose second write fails, as a full disk does."""

                    def __init__(self, f):
                        self.f, self.writes = f, 0

                    def __enter__(self):
                        return self

                    def __exit__(self, *exc):
                        return self.f.__exit__(*exc)

                    def write(self, data):
                        self.writes += 1
                        if self.writes == 2:
                            raise OSError(28, "No space left on device")
                        return self.f.write(data)

                def failing_open(path, mode="r", *args, **kwargs):
                    f = real_open(path, mode, *args, **kwargs)
                    return Flaky(f) if str(path).endswith(".part") else f

                sd.open = failing_open          # the tool's own name for open
                o_full = d / "out-disk-full"
                try:
                    code, _, err = run_tool(["--base-dir", str(b),
                                             "--manifest", str(d / "man.json"),
                                             "--dest-dir", str(o_full),
                                             "--only-shards", SHARD])
                finally:
                    del sd.open
                partials = sorted(str(x.relative_to(d)) for x in d.rglob("*.part"))
                clean = (code == 2 and "could not be rebuilt" in err
                         and not partials and not list(o_full.iterdir()))
                judge("16", clean, "a write that fails midway: "
                      f"exit {code}, {len(partials)} partial file(s) left anywhere")

                # case 17 (under both header variants): a build whose tensor layout is not the
                # base's — one tensor renamed here — cannot be spliced
                renamed = d / "renamed.safetensors"
                write_safetensors(renamed, {"a": t_a2, "b": t_b2, "renamed": t_c}, False)
                other_build = renamed.read_bytes()

                def other_tree(repo, revision):
                    return fake_tree(repo, revision)

                def other_range(url, start, end):
                    return other_build[start:end + 1]

                sd.hub_tree, sd.fetch_range = other_tree, other_range
                o_renamed = d / "out-layout"
                code, _, err = run_tool(["--base-dir", str(b),
                                         "--manifest", str(d / "man.json"),
                                         "--dest-dir", str(o_renamed),
                                         "--only-shards", SHARD])
                beside = [x.name for x in d.glob(o_renamed.name + "*")][1:]   # its .part, were one left
                refused = (code == 2 and "tensor layout differs" in err
                           and not list(o_renamed.iterdir()) and not beside)
                judge("17", refused, "build with another tensor layout: "
                      f"exit {code} (refused, nothing written)")
                sd.hub_tree, sd.fetch_range = fake_tree, fake_range

                # case 8 (once): a gated build with no token — the hub's masked
                # digest must be refused, never compared
                if case == 1:
                    def masked_tree(repo, revision):
                        # the realistic shape: a public base, a gated build
                        mine = "*" * 64 if repo == "build" else \
                            hashlib.sha256(base_bytes).hexdigest()
                        return {SHARD: {"sha256": mine, "git_sha1": None, "size": 0},
                                OTHER: {"sha256": same_sha, "git_sha1": None, "size": 0}}

                    def never_range(url, start, end):
                        raise AssertionError("a masked digest was compared and a range fetched")

                    sd.hub_tree, sd.fetch_range = masked_tree, never_range
                    o3 = d / "out-masked"
                    code, _, err = run_tool(["--base-dir", str(b),
                                             "--manifest", str(d / "man.json"),
                                             "--dest-dir", str(o3), "--only-shards", SHARD])
                    refused = (code == 2 and "masked digest for the build's " + SHARD in err
                               and not o3.exists())
                    judge("8", refused, f"gated build, no token: exit {code} (refused on the masked digest)")

                # case 9 (once): a build with a shard the base lacks — refused
                if case == 1:
                    def extra_tree(repo, revision, _bb=build_bytes, _base=base_bytes):
                        tree = fake_tree(repo, revision)
                        if repo == "build":
                            tree["model-00003-of-00002.safetensors"] = dict(tree[OTHER])
                        return tree

                    sd.hub_tree = extra_tree
                    o4 = d / "out-extra"
                    code, _, err = run_tool(["--base-dir", str(b),
                                             "--manifest", str(d / "man.json"),
                                             "--dest-dir", str(o4), "--only-shards", SHARD])
                    refused = code == 2 and "shards the base does not" in err and not o4.exists()
                    judge("9", refused, f"build with a shard the base lacks: exit {code} (refused before any write)")

                # case 10 (once): a shard the hub lists without a SHA-256 — it
                # cannot be verified, so it is refused before any write
                if case == 1:
                    def digestless_tree(repo, revision):
                        tree = fake_tree(repo, revision)
                        if repo == "build":
                            tree[SHARD] = {"sha256": None, "git_sha1": "ab" * 20, "size": 0}
                        return tree

                    sd.hub_tree = digestless_tree
                    o5 = d / "out-digestless"
                    code, _, err = run_tool(["--base-dir", str(b),
                                             "--manifest", str(d / "man.json"),
                                             "--dest-dir", str(o5), "--only-shards", SHARD])
                    refused = code == 2 and "no published SHA-256" in err and not o5.exists()
                    judge("10", refused, f"shard with no published SHA-256: exit {code} (refused)")

                # case 11 (once): the base is read, never written
                if case == 1:
                    inside = b / "splice-inside-the-base"
                    code_in, _, err_in = run_tool(["--base-dir", str(b),
                                                   "--manifest", str(d / "man.json"),
                                                   "--dest-dir", str(inside)])
                    code_same, _, _ = run_tool(["--base-dir", str(b),
                                                "--manifest", str(d / "man.json"),
                                                "--dest-dir", str(b)])
                    refused = (code_in == 2 and code_same == 2 and "inside it" in err_in
                               and not inside.exists())
                    judge("11", refused, "base directory (and a directory inside it) as the "
                          f"destination: exit {code_in}/{code_same} (refused, nothing written)")
            finally:
                sd.hub_tree, sd.fetch_range = orig_tree, orig_range
        # case 4: the full path (hard-link + metadata) and the corrupted-base refusal
        d = t / "case4"
        b, k, o = t / "case4" / "base", t / "case4" / "build", t / "case4" / "out"
        b.mkdir(parents=True); k.mkdir()
        n = 4096
        t_a = bytes(i % 256 for i in range(n))
        t_a2 = bytes((i + 3) % 256 for i in range(n))
        t_c = bytes((i * 7) % 256 for i in range(n))
        write_safetensors(b / SHARD, {"a": t_a, "c": t_c}, False)
        write_safetensors(k / SHARD, {"a": t_a2, "c": t_c}, False)
        other_bytes = b"identical-in-both" * 512
        (b / OTHER).write_bytes(other_bytes)
        meta = {f: json.dumps({"file": f}).encode() for f in sd.METADATA}
        for f, blob in meta.items():
            (b / f).write_bytes(blob)
        base_bytes, build_bytes = (b / SHARD).read_bytes(), (k / SHARD).read_bytes()

        def fake_tree4(repo, revision):
            mine = build_bytes if repo == "build" else base_bytes
            return {SHARD: {"sha256": hashlib.sha256(mine).hexdigest(),
                            "git_sha1": None, "size": len(mine)},
                    OTHER: {"sha256": hashlib.sha256(other_bytes).hexdigest(),
                            "git_sha1": None, "size": len(other_bytes)},
                    **{f: {"sha256": None, "git_sha1": sd.git_blob_sha1(blob),
                           "size": len(blob)} for f, blob in meta.items()}}

        def fake_range4(url, start, end):
            return build_bytes[start:end + 1]

        man4 = {"build": "synthetic", "repo": "build", "revision": "v",
                "base_repo": "base", "base_revision": "v0", "tensors": ["a"]}
        (d / "man.json").write_text(json.dumps(man4))
        orig_tree, orig_range = sd.hub_tree, sd.fetch_range
        sd.hub_tree, sd.fetch_range = fake_tree4, fake_range4

        def run(outdir):
            return run_tool(["--base-dir", str(b), "--manifest", str(d / "man.json"),
                             "--dest-dir", str(outdir)])[0]

        def run_err(outdir, *extra):
            _, _, err = run_tool(["--base-dir", str(b), "--manifest", str(d / "man.json"),
                                  "--dest-dir", str(outdir), *extra])
            return err

        def run_out(outdir, *extra):
            code, out, _ = run_tool(["--base-dir", str(b), "--manifest", str(d / "man.json"),
                                     "--dest-dir", str(outdir), *extra])
            return code, out

        def build_listing(overrides=None, drop=()):
            """The listing, with the build's entries changed: `overrides`
            replace, and `drop` removes, files on the build's side only."""
            def tree(repo, revision):
                out = fake_tree4(repo, revision)
                if repo == "build":
                    for f in drop:
                        del out[f]
                    out.update(overrides or {})
                return out
            return tree

        fetched = []   # every byte range the tool asks for, in these cases

        def counted_range(url, start, end):
            fetched.append(url)
            return fake_range4(url, start, end)

        try:
            code = run(o)
            files = sorted(x.name for x in o.iterdir()) if o.exists() else []
            full = (code == 0 and files == sorted([SHARD, OTHER, *sd.METADATA,
                                                   "_SPLICE_SOURCE.json"])
                    and (o / SHARD).read_bytes() == build_bytes
                    and os.path.samefile(b / OTHER, o / OTHER))
            judge("4", full, "full run: rebuilt + hard-linked + metadata + marker")
            marker = json.loads((o / "_SPLICE_SOURCE.json").read_text())
            stated = (marker.get("metadata_files") == list(sd.METADATA)
                      and marker.get("linked_shards_hash_checked") is True)
            judge("4b", stated, "the marker lists the metadata files copied and that the "
                  "links were hash-checked")

            (b / OTHER).write_bytes(other_bytes[:-1] + b"\x00")  # corrupt the local base
            o2 = d / "out-corrupt"
            code = run(o2)
            refused = code == 2 and not (o2 / OTHER).exists()
            judge("5", refused, f"corrupted local base shard: exit {code}, not linked (refused)")

            # case 5b: with the check skipped, the same damaged shard IS linked
            # — and the tool's last line says the links were not hash-checked
            o_unchecked = d / "out-corrupt-unchecked"
            code, out = run_out(o_unchecked, "--skip-verify-base")
            candid = (code == 0 and os.path.samefile(b / OTHER, o_unchecked / OTHER)
                      and "NOT hash-checked" in out)
            judge("5b", candid, "the same, with --skip-verify-base: linked, and the last "
                  "line says so")
            (b / OTHER).write_bytes(other_bytes)   # the base, whole again

            # case 13: the metadata is checked BEFORE anything is rebuilt
            sd.hub_tree, sd.fetch_range = build_listing({"config.json": {
                # the build's config.json is not the base's copy
                "sha256": None, "git_sha1": sd.git_blob_sha1(b'{"file": "changed"}'),
                "size": 0}}), counted_range
            o6 = d / "out-meta-differs"
            err = run_err(o6)
            refused = (not o6.exists() and not fetched
                       and "differs from the build's published file" in err)
            judge("13a", refused, "build's config.json is not the base's copy: refused before any "
                  f"rebuild ({len(fetched)} range fetch(es), no output directory)")

            del fetched[:]                       # each refusal is judged on its own
            token_cfg = b / "tokenizer_config.json"
            keep = token_cfg.read_bytes()
            token_cfg.unlink()
            sd.hub_tree = fake_tree4
            o7 = d / "out-meta-missing"
            err = run_err(o7)
            refused = (not o7.exists() and not fetched and "has no copy" in err)
            judge("13b", refused, "base directory lacks a file the build publishes: refused "
                  "(no output directory)")
            token_cfg.write_bytes(keep)

            del fetched[:]
            sd.hub_tree = build_listing(drop=["tokenizer.json"])
            o8 = d / "out-meta-unlisted"
            err = run_err(o8)
            refused = (not o8.exists() and not fetched
                       and "not found in the build's file list" in err)
            judge("13c", refused, "build's listing lacks a required metadata file: refused "
                  "(no output directory)")

            # case 14: the optional generation-defaults file
            gen = "generation_config.json"
            gen_bytes = json.dumps({"temperature": 1.0}).encode()
            gen_entry = {"sha256": None, "git_sha1": sd.git_blob_sha1(gen_bytes),
                         "size": len(gen_bytes)}
            (b / gen).write_bytes(gen_bytes)
            sd.hub_tree, sd.fetch_range = build_listing({gen: gen_entry}), fake_range4
            o9 = d / "out-gen"
            code = run(o9)
            marker = o9 / "_SPLICE_SOURCE.json"
            copied = (code == 0 and (o9 / gen).is_file()
                      and (o9 / gen).read_bytes() == gen_bytes
                      and marker.is_file()
                      and json.loads(marker.read_text())["metadata_files"][-1:] == [gen])
            judge("14a", copied, "build publishes generation_config.json and the base has it: "
                  "copied, and listed in the marker")

            o10 = d / "out-no-gen"
            sd.hub_tree = fake_tree4          # a build that publishes none
            code = run(o10)
            skipped = code == 0 and not (o10 / gen).exists()
            judge("14b", skipped, "build publishes none: skipped, though the base directory has one")

            (b / gen).unlink()
            del fetched[:]
            sd.hub_tree, sd.fetch_range = build_listing({gen: gen_entry}), counted_range
            o11 = d / "out-gen-missing"
            err = run_err(o11)
            refused = (not o11.exists() and not fetched and "has no copy" in err)
            judge("14c", refused, "build publishes one and the base directory has none: refused "
                  "(no output directory)")

            # case 18: a base staged as symlinks into a blobs directory — the
            # hub's cache layout — is linked by the blobs, not by the symlinks.
            # Linux's link() hard-links a symlink itself; where the platform can
            # reproduce that rule, the check runs under it.
            sd.hub_tree, sd.fetch_range = fake_tree4, fake_range4
            blob = d / "blobs" / "other"
            blob.parent.mkdir()
            blob.write_bytes(other_bytes)
            real_link, rule = os.link, "Linux's link() rule"

            def linux_link(a, b, *args, **kwargs):
                return real_link(a, b, *args, follow_symlinks=False, **kwargs)

            try:
                linux_link(blob, d / "probe")
                (d / "probe").unlink()
            except (NotImplementedError, OSError):
                linux_link, rule = real_link, "the platform's own link() rule"
            (b / OTHER).unlink()
            (b / OTHER).symlink_to(blob)
            os.link = linux_link
            o_symlinked = d / "out-symlinked-base"
            try:
                code = run(o_symlinked)
            finally:
                os.link = real_link
            linked = (code == 0 and not (o_symlinked / OTHER).is_symlink()
                      and os.path.samefile(o_symlinked / OTHER, blob)
                      and os.stat(blob).st_nlink == 2)
            judge("18", linked, f"base staged as symlinks to blobs, under {rule}: the link "
                  "is to the blob itself, not to the symlink")
            (b / OTHER).unlink()
            (b / OTHER).write_bytes(other_bytes)
        finally:
            sd.hub_tree, sd.fetch_range = orig_tree, orig_range

        # case 6: the token is for the hub alone — the redirect handler itself
        def redirected(target):
            req = urllib.request.Request(
                "https://huggingface.co/build/resolve/v/model.safetensors",
                headers={"Authorization": "Bearer t0ken", "Range": "bytes=0-7"})
            new = sd.HubOnlyAuth().redirect_request(req, None, 302, "Found", {}, target)
            return new.headers.get("Range"), new.headers.get("Authorization")

        to_cdn = redirected("https://www.example.com/build/model.safetensors?sig=1")
        to_hub = redirected("https://huggingface.co/api/resolve-cache/build/model.safetensors")
        hygiene = to_cdn == ("bytes=0-7", None) and to_hub == ("bytes=0-7", "Bearer t0ken")
        judge("6", hygiene, "token dropped on the CDN redirect, kept on the hub, Range kept on both")

        # case 6b: the same end to end — the tool's own opener chain, with the
        # connection class replaced by one that answers from a script
        class Wire:
            """The connection class the opener asks for: no socket, a canned
            answer per host, and a record of the headers each request brought."""
            script = {"huggingface.co": (302, "Found", {
                "Location": "https://www.example.com/build/" + SHARD + "?sig=1"}, b""),
                "www.example.com": (206, "Partial Content", {}, bytes(8))}
            asked = []

            def __init__(self, host, **kwargs):
                self.host, self.sock = host, None

            def set_debuglevel(self, level):
                pass

            def close(self):
                pass

            def request(self, method, url, body=None, headers=None, **kwargs):
                Wire.asked.append((self.host, dict(headers or {})))

            def getresponse(self):
                status, reason, hdrs, payload = Wire.script[self.host]
                msg = email.message.Message()
                for k, v in hdrs.items():
                    msg[k] = v
                return type("Answer", (), {
                    "status": status, "code": status, "reason": reason, "headers": msg,
                    "info": lambda self: msg, "read": lambda self, *a: payload,
                    "close": lambda self: None, "__enter__": lambda self: self,
                    "__exit__": lambda self, *exc: False})()

        real_conn, sd.AUTH = http.client.HTTPSConnection, {"Authorization": "Bearer t0ken"}
        http.client.HTTPSConnection = Wire
        try:
            body, code, _ = capture(lambda: sd.fetch_range(
                "https://huggingface.co/build/resolve/v/" + SHARD, 0, 7))
        finally:
            http.client.HTTPSConnection, sd.AUTH = real_conn, {}
        asks = {host: (h.get("Authorization"), h.get("Range")) for host, h in Wire.asked}
        end_to_end = (code == 0 and body == bytes(8) and len(Wire.asked) == 2
                      and asks["huggingface.co"] == ("Bearer t0ken", "bytes=0-7")
                      and asks["www.example.com"] == (None, "bytes=0-7"))
        judge("6b", end_to_end, "through the opener chain: hub request carries the token, the "
              "redirected request to another host carries the Range and no token")

        # case 7: the file listing is anonymous unless a token was configured
        seen = []

        class Reply:
            def __init__(self, req):
                seen.append(dict(req.header_items()))
                self.headers = {}

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self, *args):
                return b"[]"

        bypassed = []

        def never(*args, **kwargs):
            bypassed.append(1)
            raise OSError("the listing was sent without the token-scoped opener")

        real_opener, real_urlopen = sd.OPENER, urllib.request.urlopen
        sd.OPENER = type("FakeOpener", (), {"open": lambda self, req, timeout=None: Reply(req)})()
        urllib.request.urlopen = never
        try:
            sd.AUTH = {}
            sd.hub_tree("build", "v")
            sd.AUTH = {"Authorization": "Bearer t0ken"}
            sd.hub_tree("build", "v")
        except OSError:
            pass                     # counted above: sent outside the opener
        finally:
            sd.OPENER, urllib.request.urlopen, sd.AUTH = real_opener, real_urlopen, {}
        carries = (not bypassed and len(seen) == 2
                   and seen[0].get("Authorization") is None
                   and seen[1].get("Authorization") == "Bearer t0ken")
        judge("7", carries, "file listing anonymous by default, token-bearing when configured")

        # case 15: a listing of several pages is followed on the hub only
        def paged_listing(next_host):
            """A two-page listing, its first page linked to the next the way
            the hub links its pages. (result, exit code, stderr, requests)"""
            nxt = f"https://{next_host}/api/models/build/tree/v?recursive=1&cursor=2"
            first = json.dumps([{"type": "file", "path": "a", "oid": "ab" * 20,
                                 "size": 1}]).encode()
            second = json.dumps([{"type": "file", "path": "b", "oid": "cd" * 20,
                                  "size": 1}]).encode()
            asked = []

            class Page:
                def __init__(self, req):
                    asked.append((req.full_url, dict(req.header_items())))
                    later = "cursor=2" in req.full_url
                    self.body = second if later else first
                    self.headers = {} if later else {"Link": f'<{nxt}>; rel="next"'}

                def __enter__(self):
                    return self

                def __exit__(self, *exc):
                    return False

                def read(self, *args):
                    return self.body

            real_opener, real_urlopen = sd.OPENER, urllib.request.urlopen
            sd.OPENER = type("FakeOpener", (), {
                "open": lambda self, req, timeout=None: Page(req)})()
            urllib.request.urlopen = never   # a listing sent outside the opener fails
            sd.AUTH = {"Authorization": "Bearer t0ken"}
            try:
                tree, code, err = capture(lambda: sd.hub_tree("build", "v"))
            except OSError:
                tree, code, err = None, None, ""      # sent outside the opener
            finally:
                sd.OPENER, urllib.request.urlopen, sd.AUTH = real_opener, real_urlopen, {}
            return tree, code, err, asked

        tree, code, _, asked = paged_listing("huggingface.co")
        followed = (code == 0 and sorted(tree) == ["a", "b"] and len(asked) == 2
                    and all(h.get("Authorization") == "Bearer t0ken" for _, h in asked))
        judge("15a", followed, "two-page listing: both pages read, the token on both hub requests")

        tree, code, err, asked = paged_listing("www.example.com")
        refused = (code == 2 and tree is None and "leaves the hub" in err
                   and len(asked) == 1 and asked[0][0].startswith("https://huggingface.co/"))
        judge("15b", refused, "next-page link to another host: not followed, nothing sent to it")

        # case 12: a byte-range request carries the token for a hub URL only
        ranged = []

        class Partial:
            status = 206

            def __init__(self, req):
                ranged.append(dict(req.header_items()))

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self, *args):
                return bytes(8)

        real_opener = sd.OPENER
        sd.OPENER = type("FakeOpener", (), {"open": lambda self, req, timeout=None: Partial(req)})()
        try:
            sd.AUTH = {"Authorization": "Bearer t0ken"}
            sd.fetch_range("https://huggingface.co/build/resolve/v/" + SHARD, 0, 7)
            sd.fetch_range("https://www.example.com/build/" + SHARD + "?sig=1", 0, 7)
        finally:
            sd.OPENER, sd.AUTH = real_opener, {}
        scoped = (len(ranged) == 2 and ranged[0].get("Authorization") == "Bearer t0ken"
                  and ranged[1].get("Authorization") is None
                  and all(r.get("Range") == "bytes=0-7" for r in ranged))
        judge("12", scoped, "range request: token on the hub URL, none on the CDN URL, Range on both")
    print(f"\n{ok}/{total} checks pass")
    for line in crashes:
        print(f"the tool crashed during the run: {line}")
    return 0 if ok == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
