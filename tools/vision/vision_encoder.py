"""sparking vision encoder: DeepSeek-V4.1 ViT + aligner as a lightweight sidecar process.

It turns images into the LLM's embedding rows for an image span, using the checkpoint's own
reference code (inference/vision.py, inference/image_processor.py, mounted read-only), so the
preprocessing, the 2D RoPE, the 3x3 aligner and the span layout are the publisher's:

    [IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END]

Every row of the span is returned (bf16, 5120 wide): the delimiters are the learned image_start /
image_newline / image_end vectors, the IMAGE slots the aligner rows in reading order. The engine puts
them in place of the token embeddings at the span's positions (prefill only).

Protocol (TCP, 127.0.0.1 only): request  = u32 len, JSON {"images": [record, ...], "max_rows": N}
                                reply    = u32 len, JSON {"ok", "error", "images": [{rows, hash, ...}]},
                                           u64 len, the rows of every image, bf16, in order.
A record is what encoding.py's image blocks give: {"url": data-URL | http(s) URL} or {"data": b64}.
"max_rows" (optional) lowers --max-rows for one request: the cap on the rows of all its images together.
Over it the reply is {"ok": false, "code": "too_many_rows", "error"} and encoding stops at that image.
"""

import argparse
from collections import OrderedDict
import hashlib
import json
import os
import socket
import socketserver
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image

Image.MAX_IMAGE_PIXELS = 40_000_000  # PIL refuses images over twice this (decompression bombs)

p = argparse.ArgumentParser()
p.add_argument("--model", default="/model")
p.add_argument("--host", default="127.0.0.1")
p.add_argument("--port", type=int, default=18950)
p.add_argument("--max-images", type=int, default=100)


def _default_cache_mib():
    v = os.environ.get("VISION_CACHE_MIB")
    if v is None:
        return 1024
    try:
        return max(0, int(v))
    except ValueError:
        if v != "":
            print(f"warning: invalid VISION_CACHE_MIB={v!r}; defaulting to 1024", file=sys.stderr, flush=True)
        return 1024


p.add_argument("--cache-mib", type=int, default=_default_cache_mib(), help="LRU embedding cache size in MiB (0 disables)")
# The rows (image tokens) of all the images of one request together. Memory follows rows, not the number
# of images: each row is 10 KiB here, again in the front-end and again in the engine. dsfront sends its
# own cap (--max-image-rows, the same default) with each request; the lower of the two applies.
p.add_argument("--max-rows", type=int, default=40000)
p.add_argument("--max-bytes", type=int, default=32 << 20)  # per fetched image
p.add_argument("--max-video-bytes", type=int, default=128 << 20)
p.add_argument("--video-timeout-s", type=float, default=60)
p.add_argument("--idle-unload-s", type=float, default=0)   # 0: keep the weights resident
a = p.parse_args()

sys.path.insert(0, os.path.join(a.model, "inference"))
import image_processor as ip  # noqa: E402  (the checkpoint's own code)
import vision as _vision  # noqa: E402
from vision import Aligner, ViT  # noqa: E402

# The reference calls scaled_dot_product_attention on 3D strided views ([heads, n, d] after a
# transpose), which only the MATH backend takes (42 ms per layer at 3.8k patches on GB10). The same
# function on a contiguous 4D view runs the flash kernel (0.65 ms); outputs agree to bf16 rounding.
import torch.nn.functional as _F  # noqa: E402


class _FShim:
    def __getattr__(self, n):
        return getattr(_F, n)

    @staticmethod
    def scaled_dot_product_attention(q, k, v, *a, **kw):
        if q.dim() == 3:
            return _F.scaled_dot_product_attention(q.unsqueeze(0).contiguous(), k.unsqueeze(0).contiguous(),
                                                   v.unsqueeze(0).contiguous(), *a, **kw)[0]
        return _F.scaled_dot_product_attention(q, k, v, *a, **kw)


if os.environ.get("VISION_SDPA_REF", "0") != "1":
    _vision.F = _FShim()

with open(os.path.join(a.model, "inference", "config.json")) as _f:
    cfg = json.load(_f)
args = SimpleNamespace(**cfg)
assert args.vision_n_layers > 0

_model = None
_lock = threading.Lock()
_video_lock = threading.Lock()
_last = time.time()


def log(*x):
    print(time.strftime("%H:%M:%S"), *x, flush=True)


def load():
    """ViT, aligner and the three delimiter vectors, bf16 on the GPU (the reference's dtypes)."""
    global _model
    if _model is not None:
        return _model
    from safetensors import safe_open

    t0 = time.time()
    with open(os.path.join(a.model, "model.safetensors.index.json")) as _f:
        idx = json.load(_f)["weight_map"]
    want = [k for k in idx if k.startswith(("vision.", "aligner.", "image_"))]
    sd = {}
    for f in sorted({idx[k] for k in want}):
        with safe_open(os.path.join(a.model, f), framework="pt", device="cpu") as h:
            for k in want:
                if idx[k] == f:
                    sd[k] = h.get_tensor(k)
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device("cuda")  # as generate.py: the RoPE tables (get_vision_cos_sin) are made on it
    vit, aligner = ViT(args), Aligner(args)
    vit.load_state_dict({k[len("vision."):]: v for k, v in sd.items() if k.startswith("vision.")}, strict=True)
    aligner.load_state_dict({k[len("aligner."):]: v for k, v in sd.items() if k.startswith("aligner.")}, strict=True)
    vit.eval(), aligner.eval()
    delim = {k: sd[k].to("cuda", torch.bfloat16) for k in ("image_start", "image_newline", "image_end")}
    _model = (vit, aligner, delim)
    log(f"loaded {len(sd)} tensors in {time.time() - t0:.1f} s; cuda allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB")
    return _model


class MediaError(ValueError):
    """A request's image or video cannot be taken; the message is ours and goes to the client as it is."""


def _public(host, kind="image"):
    """Only public addresses are fetched (no loopback, private, link-local or reserved: no SSRF into the
    cluster); VISION_ALLOW_PRIVATE=1 lifts it for tests. `kind` names the input in the message."""
    import ipaddress

    if not host or host.lower() == "localhost":
        if os.environ.get("VISION_ALLOW_PRIVATE", "0") != "1":
            raise MediaError("%s URL host %s is not a public address" % (kind, host))
    infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    if not infos:
        raise MediaError("cannot resolve %s URL host %s" % (kind, host))
    if os.environ.get("VISION_ALLOW_PRIVATE", "0") == "1":
        return infos[0][4][0]
    chosen = None
    for fam, _, _, _, sa in infos:
        addr = sa[0].split("%")[0]
        ip = ipaddress.ip_address(addr)
        ip = getattr(ip, "ipv4_mapped", None) or ip
        if not ip.is_global or ip.is_multicast or ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            raise MediaError("%s URL host %s is not a public address" % (kind, host))
        if chosen is None:
            chosen = addr
    return chosen


def _fetch_http_pinned(url, limit, kind="image"):
    """Fetch http(s) URL while pinning the resolved IP on the TCP socket (no DNS-rebinding TOCTOU,
    no FTP redirects, and no environment proxy bypass)."""
    import http.client
    import ssl
    from urllib.parse import urljoin, urlsplit

    total_timeout = 60.0 if kind == "video" else 30.0
    deadline = time.monotonic() + total_timeout
    cur = url
    for _ in range(4):
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise MediaError("timeout fetching %s URL" % kind)
        u = urlsplit(cur)
        if u.scheme not in ("http", "https") or not u.hostname:
            raise MediaError("%s url must be a data: URL or http(s)" % kind)
        if any(c in u.hostname for c in "\r\n\x00") or any(c in (u.path or "") for c in "\r\n\x00") or any(c in (u.query or "") for c in "\r\n\x00"):
            raise MediaError("invalid characters in %s URL" % kind)
        pinned_ip = _public(u.hostname, kind)
        port = u.port or (443 if u.scheme == "https" else 80)
        path = (u.path or "/") + (f"?{u.query}" if u.query else "")
        conn = http.client.HTTPConnection(pinned_ip, port, timeout=min(20.0, max(1.0, rem)))
        try:
            conn.connect()
            if u.scheme == "https":
                ctx = ssl.create_default_context()
                conn.sock = ctx.wrap_socket(conn.sock, server_hostname=u.hostname)
            raw_host = f"[{u.hostname}]" if ":" in u.hostname else u.hostname
            host_hdr = raw_host if u.port is None else f"{raw_host}:{u.port}"
            conn.putrequest("GET", path, skip_host=True)
            conn.putheader("Host", host_hdr)
            conn.putheader("User-Agent", "sparking-vision/1.0")
            conn.putheader("Connection", "close")
            conn.endheaders()
            resp = conn.getresponse()
            if resp.status in (301, 302, 303, 307, 308):
                loc = resp.getheader("Location")
                if not loc:
                    raise MediaError("broken redirect fetching %s" % kind)
                cur = urljoin(cur, loc)
                continue
            if resp.status != 200:
                raise MediaError("upstream returned HTTP %d for %s" % (resp.status, kind))
            buf = bytearray()
            while True:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise MediaError("timeout fetching %s URL" % kind)
                if conn.sock is not None:
                    conn.sock.settimeout(min(20.0, rem))
                chunk = resp.read(min(65536, limit + 1 - len(buf)))
                if not chunk:
                    break
                buf += chunk
                if len(buf) > limit:
                    raise MediaError("%s larger than %d bytes" % (kind, limit))
            return bytes(buf)
        except MediaError:
            raise
        except Exception as e:
            raise MediaError("cannot fetch %s URL" % kind) from e
        finally:
            conn.close()
    raise MediaError("too many redirects fetching %s" % kind)


def fetch(record, max_bytes=None, kind="image"):
    """Image (or, for kind "video", clip) bytes from a record (image_processor.load_image_bytes, with a
    size cap for URLs). The messages name the input by `kind`."""
    limit = a.max_bytes if max_bytes is None else max_bytes
    url = record.get("url")
    if isinstance(url, str) and url.startswith(("http://", "https://")):
        return _fetch_http_pinned(url, limit, kind)
    if isinstance(url, str) and url and not url.startswith("data:"):
        raise MediaError("%s url must be a data: URL or http(s)" % kind)  # no local paths over the API
    src = record.get("source")
    if isinstance(src, dict) and src.get("url") and not src.get("data"):
        return fetch({"url": src["url"]}, limit, kind)
    raw = ip.load_image_bytes(record)
    if len(raw) > limit:
        raise MediaError("%s larger than %d bytes" % (kind, limit))
    return raw


def fetch_video(record):
    """A clip's bytes. Our own refusals (MediaError) go to the client as they are; anything a library
    raises while fetching or unpacking (urllib's "<urlopen error [Errno -2] ...>", base64's "Incorrect
    padding", a socket timeout) is logged and replaced by plain words."""
    from urllib.error import HTTPError

    try:
        return fetch(record, a.max_video_bytes, "video")
    except MediaError:
        raise
    except HTTPError as e:
        raise MediaError("could not fetch the video: the server answered HTTP %d" % e.code) from e
    except Exception as e:  # noqa: BLE001
        log("video fetch failed:", repr(e))
        url = record.get("url") or (record.get("source") or {}).get("url") if isinstance(record, dict) else None
        if isinstance(url, str) and url.startswith(("http://", "https://")):
            raise MediaError("could not fetch the video from its URL") from e
        raise MediaError("the video data is not valid base64") from e


def decode_videos(req):
    videos = req.get("videos")
    budget = req.get("frame_budget", a.max_images)
    if not isinstance(budget, int) or isinstance(budget, bool) or not 1 <= budget <= a.max_images:
        raise MediaError("invalid video frame budget")
    if not isinstance(videos, list) or not 1 <= len(videos) <= budget:
        raise MediaError("not enough frame budget for the videos")
    results = []
    with _video_lock:
        for record in videos:
            count = record.get("max_frames", 32)
            if not isinstance(count, int) or isinstance(count, bool) or not 1 <= count <= a.max_images:
                raise MediaError("max_frames must be an integer between 1 and %d" % a.max_images)
            count = min(count, budget // len(videos))
            raw = fetch_video(record)
            with tempfile.TemporaryDirectory(prefix="vision-video-") as tmp:
                clip = Path(tmp) / "clip"
                clip.write_bytes(raw)
                try:
                    result = subprocess.run(
                        [sys.executable, str(Path(__file__).with_name("video_frames.py")), str(clip), "--max-frames", str(count)],
                        capture_output=True, timeout=a.video_timeout_s, check=False,
                    )
                except subprocess.TimeoutExpired as e:
                    raise MediaError("video decoding timed out") from e
            # The decoder answers in plain words (video_frames.VideoError). Whatever else comes out of the
            # subprocess (a crash, no JSON, a library's error text on stderr) is logged here and the
            # client is told the clip is not a readable video.
            if result.stderr.strip():
                log("video decoder stderr:", result.stderr[-400:].decode(errors="replace").strip())
            try:
                decoded = json.loads(result.stdout)
            except (ValueError, UnicodeError):
                decoded = None
            if not isinstance(decoded, dict) or result.returncode or not decoded.get("ok"):
                said = decoded.get("error") if isinstance(decoded, dict) else None
                if not isinstance(said, str) or not said or result.returncode not in (0, 1):
                    log("video decoder failed: exit %s, %d B of output" % (result.returncode, len(result.stdout)))
                    said = "not a readable video"
                raise MediaError(said)
            if not isinstance(decoded.get("duration"), (int, float)) or not isinstance(decoded.get("frames"), list):
                raise MediaError("not a readable video")
            results.append({"duration": decoded["duration"], "frames": decoded["frames"]})
            log(f"video {len(raw)} B, {decoded['duration']:.3f} s -> {len(decoded['frames'])} timestamped frames")
    return results


@torch.inference_mode()
def measure(raw: bytes):
    """One image read and cut into ViT patches, and the layout of its span (the reference's load_image
    and image_token_types): CPU work. `types.numel()` is the rows the image will take, known here,
    before the ViT has run on it."""
    with torch.device("cuda"):  # the same default device as `encode`, as before the two were split
        patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w = ip.load_image({"data": raw}, args)
        types = ip.image_token_types(n_llm_h, n_llm_w)
    return patches, types, (n_vit_h, n_vit_w, n_llm_h, n_llm_w)


@torch.inference_mode()
def encode(patches, types, grid):
    """A measured image's span rows [n, 5120] bf16 and its grid (the reference's encode_image +
    merge_image_embeddings, for one span)."""
    vit, aligner, delim = load()
    with torch.device("cuda"):  # set_default_device is per thread; the RoPE tables are made here
        return _encode(patches, types, grid, vit, aligner, delim)


def _encode(patches, types, grid, vit, aligner, delim):
    n_vit_h, n_vit_w, n_llm_h, n_llm_w = grid
    feats = aligner(vit(patches.to("cuda"), n_vit_h, n_vit_w), n_vit_h, n_vit_w)  # [n_llm_h * n_llm_w, 5120]
    assert feats.shape[0] == n_llm_h * n_llm_w, (feats.shape, n_llm_h, n_llm_w)
    t = types.to("cuda")
    span = torch.empty((t.numel(), feats.shape[1]), dtype=torch.bfloat16, device="cuda")
    span[t == ip.IMAGE_START] = delim["image_start"]
    span[t == ip.IMAGE_END] = delim["image_end"]
    span[t == ip.IMAGE_NEW_LINE] = delim["image_newline"]
    span[t == ip.IMAGE] = feats.to(torch.bfloat16)
    return span, (n_vit_h, n_vit_w, n_llm_h, n_llm_w)


class TooManyRows(ValueError):
    """The images of one request take more rows than the cap (the reply's code: too_many_rows)."""


def row_limit(req):
    """The cap on a request's rows in total: --max-rows, or the request's own max_rows when lower."""
    limit = a.max_rows
    asked = req.get("max_rows")
    if isinstance(asked, int) and not isinstance(asked, bool) and asked > 0:
        limit = min(limit, asked)
    return limit


# Bounded LRU cache of encoded image spans, keyed by the full SHA-256 of the raw image bytes.
# _cache_lock is a leaf lock: never acquire _lock inside it, and never do PIL/CUDA work under it.
_emb_cache = OrderedDict()  # sha256 bytes -> (rows, hash_u64, grid, blob_bytes)
_emb_cache_bytes = 0
_cache_lock = threading.Lock()
_cache_hits = 0
_cache_misses = 0


def _cache_cap():
    return max(0, a.cache_mib) * (1 << 20)


def _cache_clear():
    global _emb_cache_bytes, _cache_hits, _cache_misses
    with _cache_lock:
        _emb_cache.clear()
        _emb_cache_bytes = 0
        _cache_hits = 0
        _cache_misses = 0


def _cache_stats():
    with _cache_lock:
        return {"hits": _cache_hits, "misses": _cache_misses, "entries": len(_emb_cache),
                "bytes": _emb_cache_bytes, "max_bytes": _cache_cap()}


def handle(req):
    global _emb_cache_bytes, _cache_hits, _cache_misses
    recs = req.get("images") or []
    if not recs or len(recs) > a.max_images:
        raise ValueError("between 1 and %d images per request" % a.max_images)
    limit, total = row_limit(req), 0
    out, blobs = [], []
    # Fetch external URLs and hash image bytes outside ALL locks so slow origins and CPU work never block
    # other requests, and an all-hit request never needs the GPU lock.
    items = []
    for k, r in enumerate(recs, 1):
        t0 = time.time()
        raw = fetch(r)
        digest = hashlib.sha256(raw).digest()
        hash64 = int.from_bytes(digest[:8], "little")
        items.append((k, raw, digest, hash64, t0))
    cap = _cache_cap()
    hits = [None] * len(items)
    if cap > 0:
        with _cache_lock:
            for idx, (_, _, digest, _, _) in enumerate(items):
                entry = _emb_cache.get(digest)
                if entry is not None:
                    _emb_cache.move_to_end(digest)
                    _cache_hits += 1
                    hits[idx] = entry
    if cap > 0 and all(h is not None for h in hits):
        for idx, (k, raw, digest, hash64, t0) in enumerate(items):
            rows, cached_hash, g, blob = hits[idx]
            total += rows
            if total > limit:
                raise TooManyRows("at most %d image tokens per request; the first %d of %d images already take %d"
                                  % (limit, k, len(recs), total))
            ms = 1e3 * (time.time() - t0)
            blobs.append(blob)
            out.append({"rows": rows, "hash": cached_hash, "grid": g, "ms": round(ms, 1),
                        "bytes": len(raw), "cached": True})
            log(f"image {len(raw)} B -> {g[2]}x{g[3]} tokens ({rows} rows) in {ms:.1f} ms (cache hit)")
        return out, blobs
    with _lock:
        for idx, (k, raw, digest, hash64, t0) in enumerate(items):
            entry = hits[idx]
            if entry is None and cap > 0:
                with _cache_lock:  # double-check: another thread may have populated this digest meanwhile
                    entry = _emb_cache.get(digest)
                    if entry is not None:
                        _emb_cache.move_to_end(digest)
                        _cache_hits += 1
            if entry is not None:
                rows, cached_hash, g, blob = entry
                total += rows
                if total > limit:
                    raise TooManyRows("at most %d image tokens per request; the first %d of %d images already take %d"
                                      % (limit, k, len(recs), total))
                ms = 1e3 * (time.time() - t0)
                blobs.append(blob)
                out.append({"rows": rows, "hash": cached_hash, "grid": g, "ms": round(ms, 1),
                            "bytes": len(raw), "cached": True})
                log(f"image {len(raw)} B -> {g[2]}x{g[3]} tokens ({rows} rows) in {ms:.1f} ms (cache hit)")
                continue
            t0 = time.time()  # per-encode timing inside the miss loop (not before _lock)
            patches, types, grid = measure(raw)
            total += types.numel()
            if total > limit:  # stop here, before the ViT runs on this image: it and the rest are never encoded
                raise TooManyRows("at most %d image tokens per request; the first %d of %d images already take %d"
                                  % (limit, k, len(recs), total))
            span, g = encode(patches, types, grid)
            assert span.shape[0] == types.numel(), (span.shape, types.numel())
            torch.cuda.synchronize()
            ms = 1e3 * (time.time() - t0)
            rows = span.shape[0]
            blob = span.view(torch.int16).cpu().numpy().tobytes()
            if cap > 0:
                with _cache_lock:
                    _cache_misses += 1
                    if len(blob) <= cap:
                        old = _emb_cache.pop(digest, None)
                        if old is not None:
                            _emb_cache_bytes -= len(old[3])
                        while _emb_cache and _emb_cache_bytes + len(blob) > cap:
                            _, evicted = _emb_cache.popitem(last=False)
                            _emb_cache_bytes -= len(evicted[3])
                        _emb_cache[digest] = (rows, hash64, g, blob)
                        _emb_cache_bytes += len(blob)
            blobs.append(blob)
            out.append({"rows": rows, "hash": hash64, "grid": g, "ms": round(ms, 1), "bytes": len(raw)})
            log(f"image {len(raw)} B -> {g[2]}x{g[3]} tokens ({rows} rows) in {ms:.0f} ms")
    return out, blobs


def recv_exact(s, n):
    b = bytearray()
    while len(b) < n:
        c = s.recv(min(1 << 20, n - len(b)))
        if not c:
            raise ConnectionError("closed")
        b += c
    return bytes(b)


_conn_sem = threading.BoundedSemaphore(8)


class H(socketserver.BaseRequestHandler):
    def handle(self):
        global _last
        if not _conn_sem.acquire(timeout=15.0):
            return
        try:
            s = self.request
            s.settimeout(30.0)
            while True:
                try:
                    (n,) = struct.unpack("<I", recv_exact(s, 4))
                except (ConnectionError, socket.timeout, OSError):
                    return
                if n > (64 << 20):
                    return
                try:
                    req = json.loads(recv_exact(s, n))
                    if "videos" in req:
                        try:
                            hdr, data_chunks = {"ok": True, "videos": decode_videos(req)}, ()
                        except MediaError:
                            raise
                        except Exception as e:  # noqa: BLE001  (not one of our refusals: its text stays in the log)
                            log("video error:", repr(e))
                            raise MediaError("the video could not be processed") from e
                    else:
                        imgs, data_chunks = handle(req)
                        hdr = {"ok": True, "images": imgs}
                except (MediaError, TooManyRows) as e:
                    log("media refusal:", repr(e))
                    hdr, data_chunks = {"ok": False, "error": str(e)[:300]}, ()
                    if isinstance(e, TooManyRows):
                        hdr["code"] = "too_many_rows"
                except Exception as e:  # noqa: BLE001
                    log("error:", repr(e))
                    hdr, data_chunks = {"ok": False, "error": "cannot read or decode image"}, ()
                _last = time.time()
                j = json.dumps(hdr).encode()
                total_data_len = sum(len(c) for c in data_chunks)
                s.sendall(struct.pack("<I", len(j)) + j + struct.pack("<Q", total_data_len))
                for chunk in data_chunks:
                    if chunk:
                        s.sendall(chunk)
        finally:
            _conn_sem.release()


class S(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


def unloader():
    global _model
    while a.idle_unload_s > 0:
        time.sleep(30)
        with _lock:
            if _model is not None and time.time() - _last > a.idle_unload_s:
                _model = None
                torch.cuda.empty_cache()
                log("idle: weights unloaded")


if __name__ == "__main__":
    if os.environ.get("VISION_PRELOAD", "0") == "1":
        load()
    threading.Thread(target=unloader, daemon=True).start()
    srv = S((a.host, a.port), H)
    log(f"listening on {a.host}:{a.port}")
    srv.serve_forever()
