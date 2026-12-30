"""Offside voice desk: reads approved stories aloud and uploads the MP3s to the Offside API.

It runs in the cloud as the GitHub Actions job .github/workflows/voice.yml of this public repo, where
GitHub's standard runners are free, so Jude never runs out of minutes.

Our own Jude reads both editions with Chatterbox (Resemble AI, MIT) in a Naija accent, from a 10 s reference
made from the owner's own reading of Jude's script, turned into Jude's voice (owner, 30 Dec). The reference is
fetched from Offside for each run, never stored here. Chatterbox on a 4-core runner takes about 5 minutes for
a minute of speech, so each run reads a few stories and the half-hourly runs keep up.

Auth: in GitHub Actions, a short-lived GitHub-signed run token (no stored secret). On a home
computer, a key kept in Windows Credential Manager. Neither is ever printed or written to a file.

Run:  python voice_desk.py [--limit N] [--lang en|pg]
"""
import argparse
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

import os
import numpy as np

API = "https://offside-api.offsideng.workers.dev"
HERE = Path(__file__).parent
LOG = HERE / "voice_desk.log"
SR = 24000


def log(msg: str) -> None:
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def auth() -> dict:
    url, token = os.environ.get("ACTIONS_ID_TOKEN_REQUEST_URL"), os.environ.get("ACTIONS_ID_TOKEN_REQUEST_TOKEN")
    if url and token:  # GitHub Actions: a fresh signed token for each call
        req = urllib.request.Request(url + "&audience=offside-voice", headers={"authorization": "Bearer " + token})
        with urllib.request.urlopen(req, timeout=30) as r:
            return {"authorization": "Bearer " + json.loads(r.read().decode())["value"]}
    import keyring
    k = keyring.get_password("offside-voice-desk", "key")
    if not k:
        sys.exit("No voice desk key in Credential Manager.")
    return {"x-voice-key": k}


def call(method: str, path: str, body: bytes | None = None, ctype: str | None = None):
    headers = {**auth(), "user-agent": "OffsideVoiceDesk/1.0", **({"content-type": ctype} if ctype else {})}
    req = urllib.request.Request(API + path, data=body, method=method, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode())


def beats(story: dict, lang: str) -> list[tuple[str, float]]:
    """The read: headline, standfirst, then each paragraph, with a breath between them."""
    body = story["pidginBody"] if lang == "pg" else story["body"]
    out = [(story["title"].rstrip(".") + ".", 0.7)]
    if lang == "en" and story.get("summary"):
        out.append((story["summary"], 0.6))
    out += [(p, 0.45) for p in body if p.strip()]
    return out


def sentences(text: str) -> list[str]:
    """Jude reads one sentence at a time (fit() below splits any that are too long)."""
    return [x for x in re.split(r"(?<=[.!?])\s+", text.strip()) if x.strip()]


# Our own Jude, Naija accent (owner, 30 Dec): Chatterbox (Resemble AI, MIT, free) reads in the voice of a
# 10 s reference: the owner's own reading of Jude's script, turned into Jude's voice. The reference is fetched
# from Offside at the start of each run and never committed here.
JUDE_REF = HERE / "jude_ref.wav"
_jude = None


def jude():
    global _jude
    if _jude is None:
        import torch
        from chatterbox.tts import ChatterboxTTS
        torch.set_num_threads(os.cpu_count() or 4)
        model = ChatterboxTTS.from_pretrained("cpu")
        assert model.sr == SR, model.sr
        model.prepare_conditionals(str(JUDE_REF), exaggeration=0.5)
        _jude = model
    return _jude


JOINS = {"and", "but", "that", "which", "who", "after", "while", "because", "as", "when", "with", "to", "for", "from", "so"}


def fit(s: str, most: int = 30) -> list[str]:
    """Jude reads best in pieces of up to about 30 words, so split a longer sentence in two at the natural break
    nearest the middle: after a comma or semicolon, else before a joining word."""
    w = s.split()
    if len(w) <= most:
        return [s]
    mid = len(w) / 2
    cuts = [k for k in range(2, len(w) - 1) if w[k - 1][-1] in ",;:"] or \
           [k for k in range(2, len(w) - 1) if w[k].lower() in JOINS] or [len(w) // 2]
    k = min(cuts, key=lambda c: abs(c - mid))
    return fit(" ".join(w[:k]), most) + fit(" ".join(w[k:]), most)


# Words Jude says the owner's way, spelled the way they should sound (owner's picks).
SAY = {"omo": "Awmo"}  # owner, 30 Dec: the third "Omo" he heard


def respell(s: str) -> str:
    return re.sub(r"\b(" + "|".join(map(re.escape, SAY)) + r")\b", lambda m: SAY[m.group(1).lower()], s, flags=re.I)


def say(s: str) -> np.ndarray:
    model = jude()
    pieces = [model.generate(p, exaggeration=0.5, cfg_weight=0.5).numpy().astype(np.float32).reshape(-1) for p in fit(respell(s))]
    gap = np.zeros(int(SR * 0.08), dtype=np.float32)
    return np.concatenate([x for p in pieces for x in (p, gap)][:-1])


def read(story: dict, lang: str) -> np.ndarray:
    parts = []
    for text, pause in beats(story, lang):
        for s in sentences(text):
            parts += [say(s), np.zeros(int(SR * 0.18), dtype=np.float32)]
        parts.append(np.zeros(int(SR * pause), dtype=np.float32))
    return np.concatenate(parts)


def level(audio: np.ndarray) -> np.ndarray:
    """Even loudness for phone speakers (about -16 LUFS), with a soft limiter so peaks never clip."""
    speech = audio[np.abs(audio) > 0.01]  # ignore the pauses when measuring
    rms = float(np.sqrt(np.mean(speech ** 2))) if speech.size else 0.0
    if rms > 0:
        audio = audio * (10 ** (-13 / 20) / rms)
    ceiling = 10 ** (-1.5 / 20)
    return (ceiling * np.tanh(audio / ceiling)).astype(np.float32)


def to_mp3(audio: np.ndarray) -> bytes:
    """Mono, 24 kHz, 32 kbps: about a quarter of a megabyte a minute, clear for speech on a phone
    and light on fans' data. Half the size of the old 64 kbps reads, so storage lasts twice as long.
    Pure Python, so no ffmpeg needed."""
    import lameenc
    enc = lameenc.Encoder()
    enc.set_bit_rate(32)
    enc.set_in_sample_rate(SR)
    enc.set_channels(1)
    enc.set_quality(2)
    pcm = (level(audio) * 32767).astype("<i2").tobytes()
    return bytes(enc.encode(pcm) + enc.flush())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=6, help="most reads per run")
    ap.add_argument("--lang", choices=["en", "pg"], help="only this language")
    a = ap.parse_args()
    got = call("GET", "/api/voice/queue")
    if got.get("hold"):
        # The API says stop (storage nearly full). Stories still play on the phone's own voice.
        log(f"voice desk on hold: {got['hold']}")
        return
    queue = got["queue"]
    done = failed = 0
    for story in queue:
        for lang in story["need"]:
            if done >= a.limit or (a.lang and lang != a.lang):
                continue
            started = time.time()
            try:
                audio = read(story, lang)
                res = call("PUT", f"/api/voice/{story['id']}/{lang}", to_mp3(audio), "audio/mpeg")
                done += 1
                log(f"{lang} {story['title'][:60]!r}: {len(audio) / SR:.0f}s of audio in {time.time() - started:.0f}s -> {'ok' if res.get('ok') else res}")
            except Exception as e:  # one bad story never stops the rest
                failed += 1
                log(f"{lang} {story['title'][:60]!r} failed: {str(e)[:200]}")
                if failed >= 3 and not done:
                    sys.exit("Three reads failed and none worked: stopping so the run does not waste minutes.")
    log(f"run done: {done} reads, {sum(len(s['need']) for s in queue) - done} still waiting")


if __name__ == "__main__":
    main()
