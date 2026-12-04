#!/usr/bin/env python3
"""test_splice_delta.py — synthetic proof of splice-delta.py's twelve
properties, with no network and no real weights:

  1. a complete tensor list rebuilds the build's shard byte-for-byte,
  2. a build header of a DIFFERENT length (an added __metadata__ key) is
     reproduced — the data section shifts and the patch follows it,
  3. an INCOMPLETE tensor list fails closed: exit 2, no output file left,
  4. a full run links the identical shard and copies the metadata,
  5. a CORRUPTED local base shard is refused before it can be linked,
  6. a token is dropped when a download redirect leaves the hub, kept on a
     same-host redirect — and the Range header survives both,
  7. the file listing is anonymous unless a token was configured,
  8. a masked digest (a gated build, no token) is refused, never compared,
  9. a build with shards the base does not have is refused before any write,
  10. a shard with no published SHA-256 is refused — it cannot be verified,
  11. the base directory, or any directory inside it, is refused as the
     destination — before anything is fetched or written,
  12. a byte-range request carries the token for a hub URL only.

Run:  python3 tools/test_splice_delta.py     (exit 0 = all twelve hold)
"""
import contextlib
import os
import hashlib
import io
import json
import struct
import sys
import tempfile
import urllib.request
from pathlib import Path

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


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_tool(argv):
    """Run the tool's main() with the given argv; (exit code, stdout, stderr)."""
    out, err = io.StringIO(), io.StringIO()
    sys.argv = ["splice-delta.py", *argv]
    code = 0
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            sd.main()
    except SystemExit as exc:
        code = exc.code
    return code, out.getvalue(), err.getvalue()


def main() -> int:
    ok = 0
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
                print(f"[case {case}] rebuilt shard byte-identical to the build: "
                      f"{'PASS' if same else 'FAIL'}"
                      f"{' (header shifted by the added __metadata__)' if meta else ''}")
                ok += same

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
                    print(f"[case 3] incomplete tensor list: exit {code}, "
                          f"{len(leftover)} file(s) left behind — "
                          f"{'PASS (fails closed)' if fails_closed else 'FAIL'}")
                    ok += fails_closed

                # case 7 (once): a gated build with no token — the hub's masked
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
                    print(f"[case 7] gated build, no token: exit {code}, "
                          f"{'PASS (refused on the masked digest)' if refused else 'FAIL'}")
                    ok += refused
                    sd.hub_tree, sd.fetch_range = fake_tree, fake_range

                # case 8 (once): a build with a shard the base lacks — refused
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
                    print(f"[case 8] build with a shard the base lacks: exit {code}, "
                          f"{'PASS (refused before any write)' if refused else 'FAIL'}")
                    ok += refused
                    sd.hub_tree = fake_tree

                # case 9 (once): a shard the hub lists without a SHA-256 — it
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
                    print(f"[case 9] shard with no published SHA-256: exit {code}, "
                          f"{'PASS (refused)' if refused else 'FAIL'}")
                    ok += refused

                # case 10 (once): the base is read, never written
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
                    print(f"[case 10] base directory (and a directory inside it) as the "
                          f"destination: exit {code_in}/{code_same}, "
                          f"{'PASS (refused, nothing written)' if refused else 'FAIL'}")
                    ok += refused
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

        try:
            code = run(o)
            files = sorted(x.name for x in o.iterdir()) if o.exists() else []
            full = (code == 0 and files == sorted([SHARD, OTHER, *sd.METADATA,
                                                   "_SPLICE_SOURCE.json"])
                    and (o / SHARD).read_bytes() == build_bytes
                    and os.path.samefile(b / OTHER, o / OTHER))
            print(f"[case 4a] full run: rebuilt + hard-linked + metadata + marker: "
                  f"{'PASS' if full else 'FAIL'}")
            ok += full

            (b / OTHER).write_bytes(other_bytes[:-1] + b"\x00")  # corrupt the local base
            o2 = d / "out-corrupt"
            code = run(o2)
            refused = code == 2 and not (o2 / OTHER).exists()
            print(f"[case 4b] corrupted local base shard: exit {code}, not linked — "
                  f"{'PASS (refused)' if refused else 'FAIL'}")
            ok += refused
        finally:
            sd.hub_tree, sd.fetch_range = orig_tree, orig_range

        # case 5: the token is for the hub alone
        def redirected(target):
            req = urllib.request.Request(
                "https://huggingface.co/build/resolve/v/model.safetensors",
                headers={"Authorization": "Bearer t0ken", "Range": "bytes=0-7"})
            new = sd.HubOnlyAuth().redirect_request(req, None, 302, "Found", {}, target)
            return new.headers.get("Range"), new.headers.get("Authorization")

        to_cdn = redirected("https://www.example.com/build/model.safetensors?sig=1")
        to_hub = redirected("https://huggingface.co/api/resolve-cache/build/model.safetensors")
        hygiene = to_cdn == ("bytes=0-7", None) and to_hub == ("bytes=0-7", "Bearer t0ken")
        print(f"[case 5] token dropped on the CDN redirect, kept on the hub, "
              f"Range kept on both: {'PASS' if hygiene else 'FAIL'}")
        ok += hygiene

        # case 6: the file listing is anonymous unless a token was configured
        seen = []

        class Reply:
            headers = {}

            def __init__(self, req):
                seen.append(dict(req.header_items()))

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self, *args):
                return b"[]"

        real_urlopen = urllib.request.urlopen
        urllib.request.urlopen = lambda req, timeout=None: Reply(req)
        try:
            sd.AUTH = {}
            sd.hub_tree("build", "v")
            sd.AUTH = {"Authorization": "Bearer t0ken"}
            sd.hub_tree("build", "v")
        finally:
            urllib.request.urlopen = real_urlopen
            sd.AUTH = {}
        carries = (len(seen) == 2 and seen[0].get("Authorization") is None
                   and seen[1].get("Authorization") == "Bearer t0ken")
        print(f"[case 6] file listing anonymous by default, token-bearing when "
              f"configured: {'PASS' if carries else 'FAIL'}")
        ok += carries

        # case 11: a byte-range request carries the token for a hub URL only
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
        print(f"[case 11] range request: token on the hub URL, none on the CDN URL, "
              f"Range on both: {'PASS' if scoped else 'FAIL'}")
        ok += scoped
    print(f"\n{ok}/12 properties hold")
    return 0 if ok == 12 else 1


if __name__ == "__main__":
    raise SystemExit(main())
