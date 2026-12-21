# -*- coding: utf-8 -*-
"""
ATC dead-air trimmer
--------------------
Drop LiveATC audio files onto 1_Trim_Audio.bat.  Every stretch of dead air
longer than 5 seconds is cut down to a short natural pause.  Shorter gaps
(normal pauses between pilot and controller) are left alone.

Needs:  pip install numpy imageio-ffmpeg      (setup.bat does this for you)

Usage:  python atc_trim.py file1.mp3 file2.mp3 [--min-silence 5] [--pause 0.8]
                           [--threshold-db -50] [--split-minutes 30] [--no-filter]
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SR = 16000                 # speech models work at 16 kHz, so we do too
FRAME = SR // 50           # 20 ms analysis frames
FPS = SR / FRAME           # 50 frames per second
BLOCK_FRAMES = 50 * 30     # read 30 s at a time (keeps memory low for multi-hour files)


def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        found = shutil.which("ffmpeg")
        if found:
            return found
    sys.exit("ffmpeg not found. Run setup.bat first (it installs everything needed).")


def decoder(ff, path, use_filter):
    cmd = [ff, "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(SR)]
    if use_filter:
        # radio voice lives roughly between 300 and 3400 Hz: drop rumble and hiss
        cmd += ["-af", "highpass=f=150,lowpass=f=3800"]
    cmd += ["-f", "s16le", "-"]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)


def frame_levels(ff, path, use_filter):
    """Pass 1: loudness (dBFS) of every 20 ms frame."""
    p = decoder(ff, path, use_filter)
    levels = []
    leftover = b""
    bytes_block = BLOCK_FRAMES * FRAME * 2
    while True:
        chunk = p.stdout.read(bytes_block)
        if not chunk:
            break
        chunk = leftover + chunk
        usable = (len(chunk) // (FRAME * 2)) * FRAME * 2
        leftover = chunk[usable:]
        if usable == 0:
            continue
        x = np.frombuffer(chunk[:usable], dtype=np.int16).astype(np.float32) / 32768.0
        x = x.reshape(-1, FRAME)
        rms = np.sqrt((x * x).mean(axis=1) + 1e-12)
        levels.append(20 * np.log10(rms))
    p.wait()
    if leftover and len(leftover) >= 2:
        x = np.frombuffer(leftover[: len(leftover) // 2 * 2], dtype=np.int16).astype(np.float32) / 32768.0
        levels.append(np.array([20 * np.log10(np.sqrt((x * x).mean() + 1e-12))]))
    return np.concatenate(levels) if levels else np.zeros(0, dtype=np.float32)


def pick_threshold(db, manual=None):
    if manual is not None:
        return manual
    floor = float(np.percentile(db, 10))                  # quietest 10 % = background noise
    thr = max(floor + 10.0, -55.0)                        # at least 10 dB above the noise
    return float(min(thr, -28.0))                         # never so high we'd cut quiet speech


def plan_cuts(db, thr, min_silence, pause, hangover=0.35):
    """Return list of (start_frame, end_frame) intervals to KEEP, plus stats."""
    n = len(db)
    active = db > thr
    # extend every active frame a little so word endings are never clipped
    k = int(hangover * FPS)
    if k > 0 and active.any():
        kern = np.ones(2 * k + 1)
        active = np.convolve(active.astype(np.float32), kern, mode="same") > 0
    keep = np.ones(n, dtype=bool)
    min_len = int(min_silence * FPS)
    head = tail = int(pause * FPS / 2)
    # find runs of inactivity
    edges = np.diff(np.concatenate(([0], (~active).astype(np.int8), [0])))
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    cut_total = 0
    cuts = 0
    for s, e in zip(starts, ends):
        if e - s >= min_len:
            a, b = s + head, e - tail
            if b > a:
                keep[a:b] = False
                cut_total += b - a
                cuts += 1
    edges2 = np.diff(np.concatenate(([0], keep.astype(np.int8), [0])))
    ks, ke = np.where(edges2 == 1)[0], np.where(edges2 == -1)[0]
    # centres of every quiet run of 1 s or more: good places to split a long file
    centres = [int((s_ + e_) // 2) for s_, e_ in zip(starts, ends) if e_ - s_ >= int(FPS)]
    return list(zip(ks.tolist(), ke.tolist())), cuts, cut_total / FPS, keep, centres


def split_points(keep, centres, split_minutes):
    """Positions (in output samples) where a new part should start: always in a pause."""
    if not split_minutes:
        return []
    target = int(split_minutes * 60 * SR)
    kept_before = np.cumsum(keep) - keep            # kept frames before each frame
    cands = [int(kept_before[c]) * FRAME for c in centres if keep[c]]
    total_out = int(keep.sum()) * FRAME
    points, last, best = [], 0, None
    for pos in cands:
        if pos - last > target:
            cut = best if (best is not None and best > last) else pos
            points.append(cut)
            last = cut
            best = pos if pos - last <= target else None
        else:
            best = pos
    while total_out - last > 2 * target and cands:  # very long tail without pauses
        last += target
        points.append(last)
    return points


class Encoder:
    def __init__(self, ff, out_path, fmt):
        self.path = out_path
        if fmt == "mp3":
            codec = ["-c:a", "libmp3lame", "-b:a", "64k"]
        else:
            codec = ["-c:a", "pcm_s16le"]
        self.p = subprocess.Popen(
            [ff, "-v", "error", "-y", "-f", "s16le", "-ar", str(SR), "-ac", "1", "-i", "-"] + codec + [str(out_path)],
            stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def write(self, arr):
        self.p.stdin.write(arr.tobytes())

    def close(self):
        self.p.stdin.close()
        self.p.wait()


def write_trimmed(ff, path, intervals, gain, outbase, fmt, use_filter, splits):
    """Pass 2: decode again and write only the kept parts (with gain)."""
    p = decoder(ff, path, use_filter)
    out_files, part = [], 1
    suffix = "." + fmt

    def new_encoder(idx):
        name = outbase.with_name(outbase.name + ("" if not splits else "_part%d" % idx)).with_suffix(suffix)
        out_files.append(name)
        return Encoder(ff, name, fmt)

    enc = new_encoder(part)
    split_iter = iter(splits)
    next_split = next(split_iter, None)
    out_pos = 0
    pos = 0                                  # position in the input, in samples
    ivals = [(a * FRAME, b * FRAME) for a, b in intervals]
    i = 0
    bytes_block = BLOCK_FRAMES * FRAME * 2
    leftover = b""
    while True:
        chunk = p.stdout.read(bytes_block)
        if not chunk:
            break
        chunk = leftover + chunk
        usable = (len(chunk) // 2) * 2
        leftover = chunk[usable:]
        x = np.frombuffer(chunk[:usable], dtype=np.int16)
        start, end = pos, pos + len(x)
        while i < len(ivals) and ivals[i][0] < end:
            a, b = ivals[i]
            lo, hi = max(a, start) - start, min(b, end) - start
            if hi > lo:
                seg = x[lo:hi].astype(np.float32) * gain
                seg = np.clip(seg, -32768, 32767).astype(np.int16)
                # split exactly at the join positions that were planned
                while next_split is not None and out_pos + len(seg) > next_split and out_pos <= next_split:
                    cut = next_split - out_pos
                    if cut > 0:
                        enc.write(seg[:cut])
                    enc.close()
                    part += 1
                    enc = new_encoder(part)
                    seg = seg[cut:]
                    out_pos = next_split
                    next_split = next(split_iter, None)
                enc.write(seg)
                out_pos += len(seg)
            if b <= end:
                i += 1
            else:
                break
        pos = end
    p.wait()
    enc.close()
    return out_files


def fmt_time(seconds):
    seconds = int(round(seconds))
    return "%d:%02d:%02d" % (seconds // 3600, (seconds % 3600) // 60, seconds % 60)


def trim_file(path, outdir, min_silence, pause, threshold, split_minutes, use_filter, fmt):
    ff = ffmpeg_exe()
    path = Path(path)
    db = frame_levels(ff, path, use_filter)
    if len(db) == 0:
        raise RuntimeError("could not read any audio from this file")
    thr = pick_threshold(db, threshold)
    intervals, cuts, removed, keep, centres = plan_cuts(db, thr, min_silence, pause)
    if not intervals:
        raise RuntimeError("the whole file looks like silence (try --threshold-db -60)")
    total = len(db) / FPS
    # gain: bring typical speech level up to about -20 dBFS (never turn it down, max +18 dB)
    speech = db[db > thr]
    gain_db = 0.0
    if len(speech):
        gain_db = float(np.clip(-20.0 - np.percentile(speech, 90), 0.0, 18.0))
    gain = 10 ** (gain_db / 20)
    splits = split_points(keep, centres, split_minutes)
    Path(outdir).mkdir(parents=True, exist_ok=True)
    outbase = Path(outdir) / (path.stem + "_trimmed")
    files = write_trimmed(ff, path, intervals, gain, outbase, fmt, use_filter, splits)
    return {
        "files": files, "total": total, "kept": total - removed, "cuts": cuts,
        "threshold": thr, "gain_db": gain_db,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Cut dead air out of ATC audio.")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default=str(HERE / "Output" / "1_trimmed"))
    ap.add_argument("--min-silence", type=float, default=5.0, help="only cut gaps longer than this (seconds)")
    ap.add_argument("--pause", type=float, default=0.8, help="pause left in place of each cut gap (seconds)")
    ap.add_argument("--threshold-db", type=float, default=None, help="loudness below this counts as silence (auto if omitted)")
    ap.add_argument("--split-minutes", type=float, default=0, help="also split output into parts of about N minutes (0 = no split)")
    ap.add_argument("--no-filter", action="store_true", help="skip the radio-voice filter")
    ap.add_argument("--format", choices=["mp3", "wav"], default="mp3")
    a = ap.parse_args(argv)
    for f in a.files:
        print("Working on %s ..." % Path(f).name, flush=True)
        try:
            r = trim_file(f, a.out, a.min_silence, a.pause, a.threshold_db, a.split_minutes,
                          not a.no_filter, a.format)
        except Exception as e:
            print("  !! %s" % e)
            continue
        print("  %s  ->  %s   (%d gaps cut, noise threshold %.0f dB)" % (
            fmt_time(r["total"]), fmt_time(r["kept"]), r["cuts"], r["threshold"]))
        for o in r["files"]:
            print("  saved: %s" % o)


if __name__ == "__main__":
    main()
