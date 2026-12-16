"""Sampling, clipping, label checks and export for the frog labeling workflow.

Collaborator:
    load_config -> sample (adds a round of clips while there are fewer than ROUNDS)
    -> label in the annotator -> export_source

Sampling, per site and round: the site's nights with audio inside HOURS and MONTHS are
split into nights_per_site equal groups in date order, and one night is drawn from each.
Each night's eligible audio, pooled across its files, is split into segments_per_night
equal strata with one random clip in each, at least min_gap_seconds from any other clip.
Later rounds use unsampled nights first. A night runs from night_starts_at to the same
hour the next day; a file with no time in its name is its own night.

Project lead:
    ingest_source (one call per received zip) -> build_dataset (one merged, labeled table)

Everything made for a dataset goes in exports/<dataset_name>/ (segments, clips, labels, settings),
so exporting is just zipping that folder. Every path is relative to the repo folder.
"""
from __future__ import annotations

import json
import re
import shutil
import tempfile
import unicodedata
import zipfile
import zlib
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import yaml

DESIGN_YAML = Path("config/sampling.yaml")  # sampling design, set by the project lead
EXPORTS_DIR = Path("exports")  # one folder per DATASET_NAME; the audio folder is only ever read

# File names inside exports/<dataset_name>/
INVENTORY_CSV = "inventory.csv"
SEGMENTS_CSV = "segments.csv"  # the annotator loads this file
LOCK_YAML = "source.yaml"
CLIP_DIR = "clips"
LABEL_DIR = "labels"  # the annotator writes frog_labels_<initials>.csv here

AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg"}
SEP = "__"  # joins the parts of an ID: dataset__site__recording__s000000
BACKGROUND_COLUMNS = ["insects", "birds_mammals", "water", "wind", "human", "machine_static"]  # as in config/form.yaml
HIGH_RES_SUBTYPES = {"PCM_24", "PCM_32", "FLOAT", "DOUBLE"}

DESIGN_KEYS = ["nights_per_site", "segments_per_night", "segment_seconds", "min_gap_seconds",
               "night_starts_at", "max_segments_per_site", "seed"]
# Settings that decide which segments exist. They can't change once sampling has started.
LOCKED_KEYS = ["dataset_name", "file_name_pattern", "recording_time", "sites", "hours", "months",
               "segments_per_night", "segment_seconds", "min_gap_seconds", "night_starts_at", "seed"]

SEGMENT_COLUMNS = ["seq", "id", "path", "start_time", "end_time", "source", "site", "recording",
                   "source_path", "offset_s", "local_time", "night", "stratum", "sample_rate", "round"]
LABEL_COLUMNS = ["frogs", "unsure"] + BACKGROUND_COLUMNS + ["notes"]


# ─── Config ──────────────────────────────────────────────────────────────────

def load_config(dataset_name: str, data_owner: str, your_initials: str, audio_folder: str,
                file_name_pattern: str, time_format: str | None, time_zone: str,
                file_times_in_utc: bool = False, sites: list | None = None, hours: list | None = None,
                months: list | None = None, rounds: int = 1) -> dict:
    """Combine the collaborator's settings with the project's sampling design.

    Stops on anything invalid, saying where to fix it.
    """
    design = yaml.safe_load(DESIGN_YAML.read_text()) or {}

    errors = []  # collaborator settings
    clean_name = _dataset_name(dataset_name)
    if not clean_name:
        errors.append("DATASET_NAME: enter a short name for this dataset, e.g. 'ucb-ponds'")
    if not str(data_owner or "").strip():
        errors.append("DATA_OWNER: enter the name of the person who owns the recordings")
    if not re.fullmatch(r"[A-Za-z0-9-]+", str(your_initials or "")) or your_initials == "XX":
        errors.append("YOUR_INITIALS: enter your initials, e.g. 'JD'")
    if not str(audio_folder or "").strip():
        errors.append("AUDIO_FOLDER: enter the folder with your recordings")
    if "{site}" not in str(file_name_pattern):
        errors.append("FILE_NAME_PATTERN: must contain {site}")
    time_format, time_zone = time_format or None, time_zone or None
    if time_format and "%" not in str(time_format):
        errors.append("TIME_FORMAT: use % codes, e.g. '%Y%m%d_%H%M%S', or None if file names have no time")
    if time_zone:
        try:
            pd.Timestamp(0).tz_localize(time_zone)
        except Exception:
            errors.append(f"TIME_ZONE: use a time zone name such as 'America/Los_Angeles' (got {time_zone!r})")
    if not isinstance(file_times_in_utc, bool):
        errors.append("FILE_TIMES_IN_UTC: use True or False")
    elif file_times_in_utc and time_format and not time_zone:
        errors.append("TIME_ZONE: needed when FILE_TIMES_IN_UTC = True, to turn UTC file times into local hours")
    if not time_format and (hours or months):
        errors.append("HOURS and MONTHS need TIME_FORMAT, to read the time from each file name")
    for name, values, lo, hi in (("HOURS", hours, 0, 23), ("MONTHS", months, 1, 12)):
        if values is not None and not (isinstance(values, (list, tuple)) and len(values)
                                       and all(isinstance(v, int) and lo <= v <= hi for v in values)):
            errors.append(f"{name}: use a list of whole numbers from {lo} to {hi}, or None for all")
    if sites is not None and not (isinstance(sites, (list, tuple)) and len(sites)
                                  and all(isinstance(s, str) and s.strip() for s in sites)):
        errors.append('SITES: use a list of site names, e.g. ["POND3", "POND7"], or None for all')
    if not isinstance(rounds, int) or rounds < 1:
        errors.append("ROUNDS: use a whole number of 1 or more")

    design_errors = []  # sampling design
    missing = [k for k in DESIGN_KEYS if k not in design]
    if missing:
        design_errors.append("missing: " + ", ".join(missing))
    else:
        for key in ("nights_per_site", "segments_per_night", "segment_seconds", "max_segments_per_site"):
            if not isinstance(design[key], int) or design[key] < 1:
                design_errors.append(f"{key}: must be a whole number of 1 or more")
        if not isinstance(design["min_gap_seconds"], (int, float)) or design["min_gap_seconds"] < 0:
            design_errors.append("min_gap_seconds: must be 0 or more")
        if not isinstance(design["night_starts_at"], int) or not 0 <= design["night_starts_at"] <= 23:
            design_errors.append("night_starts_at: must be a whole hour from 0 to 23")

    msg = []
    if errors:
        msg.append("Fix these settings:\n  " + "\n  ".join(errors))
    if design_errors:
        msg.append("Fix these sampling design settings:\n  " + "\n  ".join(design_errors))
    if msg:
        raise ValueError("\n".join(msg))
    if clean_name != dataset_name:
        print(f"DATASET_NAME {dataset_name!r} is saved as {clean_name!r}.")
    return {**design, "dataset_name": clean_name, "data_owner": data_owner, "your_initials": your_initials,
            "audio_folder": audio_folder, "file_name_pattern": file_name_pattern,
            # TIME_ZONE is only used to convert UTC file times, so it's stored (and locked) only then
            "recording_time": {"format": time_format, "file_times_in_utc": bool(time_format and file_times_in_utc),
                               "time_zone": time_zone if time_format and file_times_in_utc else None},
            "sites": sorted({_clean(s) for s in sites}) if sites else None,  # sorted, so the lock compares sets
            "hours": sorted(set(hours)) if hours else None,
            "months": sorted(set(months)) if months else None,
            "rounds": rounds}


def _dataset_name(text) -> str:
    """A safe folder, file and ID name: 'UCB Ponds' -> 'ucb-ponds', 'Café_2024' -> 'cafe_2024'.

    Lowercase (macOS and Windows don't tell 'A' from 'a' in folder names), letters and digits
    joined by single hyphens or underscores, never '__' (it separates the parts of a clip ID).
    """
    text = unicodedata.normalize("NFKD", str(text or "")).encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-z0-9_]+", "-", text.strip().lower())
    text = re.sub(r"_{2,}", "_", text)
    return re.sub(r"[-_]{2,}", "-", text).strip("-_")


def _dir(cfg: dict) -> Path:
    """exports/<dataset_name>/: everything the workflow makes for this dataset."""
    return EXPORTS_DIR / cfg["dataset_name"]


def _label_files(cfg: dict) -> list:
    return sorted((_dir(cfg) / LABEL_DIR).glob("*.csv"))


def _check_lock(cfg: dict, have_segments: bool) -> None:
    """Refuse to sample if a locked setting changed after the first round."""
    locked = {k: cfg[k] for k in LOCKED_KEYS}
    lock = _dir(cfg) / LOCK_YAML
    if have_segments and lock.exists():
        stored = (yaml.safe_load(lock.read_text()) or {}).get("locked", {})
        changed = [k for k in LOCKED_KEYS if k in stored and stored[k] != locked[k]]
        if changed:
            raise ValueError(
                f"These settings changed after sampling started: {', '.join(changed)}.\n"
                f"Change them back to the values in {lock}, or use a new DATASET_NAME to start over.")
        return
    (_dir(cfg) / LABEL_DIR).mkdir(parents=True, exist_ok=True)
    lock.write_text(yaml.safe_dump(
        {"dataset_name": cfg["dataset_name"], "data_owner": cfg["data_owner"],
         "created": date.today().isoformat(), "locked": locked}, sort_keys=False))


# ─── Inventory ───────────────────────────────────────────────────────────────

def _clean(text: str) -> str:
    """Make text safe for IDs and file names: letters, digits, - and _ only, never '__'."""
    text = re.sub(r"[^A-Za-z0-9_-]", "-", str(text).strip())
    return re.sub(r"_{2,}", "_", text).strip("_") or "x"


def _pattern_regex(pattern: str) -> re.Pattern:
    """'{site}/{_}' -> regex. {_} skips a part; other {names} become columns."""
    out, names = "", set()
    for piece in re.split(r"(\{\w*\})", pattern.strip("/")):
        token = re.fullmatch(r"\{(\w*)\}", piece)
        if not token:
            out += re.escape(piece)
        elif token.group(1) in ("", "_"):
            out += r"[^/]*?"
        else:
            name = token.group(1)
            if name in names:
                raise ValueError(f"FILE_NAME_PATTERN: {{{name}}} appears twice")
            names.add(name)
            out += rf"(?P<{name}>[^/]+?)"
    return re.compile(out)


def _time_regex(fmt: str) -> re.Pattern:
    widths = {"%Y": r"\d{4}", "%y": r"\d{2}", "%m": r"\d{2}", "%d": r"\d{2}",
              "%H": r"\d{2}", "%M": r"\d{2}", "%S": r"\d{2}", "%j": r"\d{3}"}
    parts = re.split(r"(%[a-zA-Z])", fmt)
    return re.compile("".join(widths.get(p, re.escape(p)) for p in parts))


def _parse_time(stem: str, fmt: str | None, rx: re.Pattern | None):
    if not fmt:
        return pd.NaT
    m = rx.search(stem)
    if not m:
        return pd.NaT
    try:
        return pd.Timestamp(datetime.strptime(m.group(0), fmt))
    except ValueError:
        return pd.NaT


def build_inventory(cfg: dict) -> pd.DataFrame:
    """List every audio file at the chosen SITES and read site and local start time from its path."""
    root = Path(cfg["audio_folder"])
    rx = _pattern_regex(cfg["file_name_pattern"])
    tcfg = cfg["recording_time"]
    trx = _time_regex(tcfg["format"]) if tcfg["format"] else None

    rows, unreadable = [], []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in AUDIO_EXTENSIONS or path.name.startswith("."):
            continue  # not audio, or a hidden macOS "._" copy
        rel = path.relative_to(root)
        try:
            info = sf.info(path)
        except Exception:
            unreadable.append(rel.as_posix())
            continue
        if info.duration <= 0:
            unreadable.append(rel.as_posix())
            continue
        m = rx.fullmatch(rel.with_suffix("").as_posix())
        fields = dict(m.groupdict()) if m else {"site": rel.parts[0] if len(rel.parts) > 1 else "unknown"}
        rows.append({
            "source_path": rel.as_posix(),
            "site": _clean(fields.pop("site")),
            "recording": _clean(path.stem),
            "folder": _clean(path.parent.name),
            "start_file_time": _parse_time(path.stem, tcfg["format"], trx),
            "duration_s": round(info.duration, 3),
            "sample_rate": info.samplerate,
            "channels": info.channels,
            "subtype": info.subtype,
            "pattern_ok": bool(m),
            **{k: _clean(v) for k, v in fields.items()},
        })
    if not rows:
        raise FileNotFoundError(f"No readable audio files in {root.resolve()}")
    inv = pd.DataFrame(rows)

    # Two recorders at one site can write the same file name: add the folder name in front.
    dup = inv.duplicated(["site", "recording"], keep=False)
    inv.loc[dup, "recording"] = inv.loc[dup, "folder"] + "-" + inv.loc[dup, "recording"]
    still = inv[inv.duplicated(["site", "recording"], keep=False)]
    if len(still):
        raise ValueError("These files would get the same recording ID:\n"
                         + "\n".join(still.source_path.head(10)))

    if cfg["sites"]:
        unknown = sorted(set(cfg["sites"]) - set(inv.site))
        if unknown:
            raise ValueError(f"SITES: not found in AUDIO_FOLDER: {', '.join(unknown)}. "
                             f"Sites found: {', '.join(sorted(inv.site.unique()))}")
        print(f"Sampling {len(cfg['sites'])} of {inv.site.nunique()} sites (SITES)")
        inv = inv[inv.site.isin(cfg["sites"])]

    # File times are local clock times already, unless the recorder wrote UTC
    t = pd.to_datetime(inv.start_file_time)
    if tcfg["file_times_in_utc"] and t.notna().any():
        t = t.dt.tz_localize("UTC").dt.tz_convert(tcfg["time_zone"]).dt.tz_localize(None)
    inv = inv.assign(start_local=t).drop(columns=["start_file_time"])
    # Time order within each site; recordings with no time follow, in file-name order
    inv = inv.sort_values(["site", "start_local", "source_path"]).reset_index(drop=True)

    _dir(cfg).mkdir(parents=True, exist_ok=True)
    inv.to_csv(_dir(cfg) / INVENTORY_CSV, index=False)

    summary = inv.groupby("site").agg(
        files=("source_path", "size"), hours=("duration_s", lambda d: round(d.sum() / 3600, 1)),
        with_time=("start_local", lambda s: f"{s.notna().mean():.0%}"),
        pattern_ok=("pattern_ok", lambda s: f"{s.mean():.0%}"))
    print(f"{len(inv)} recordings at {inv.site.nunique()} sites -> {_dir(cfg) / INVENTORY_CSV}")
    if unreadable:
        print(f"Skipped {len(unreadable)} unreadable or empty files, e.g. {unreadable[0]}")
    if not inv.pattern_ok.all():
        print(f"{(~inv.pattern_ok).sum()} files don't match FILE_NAME_PATTERN; their site is the top folder name. "
              f"Example: {inv.loc[~inv.pattern_ok, 'source_path'].iloc[0]}")
    too_short = (inv.duration_s < cfg["segment_seconds"]).sum()
    if too_short:
        print(f"{too_short} files are shorter than {cfg['segment_seconds']} s, so no clips can come from them.")
    if inv.start_local.isna().any():
        note = " HOURS and MONTHS can't apply to them." if cfg["hours"] or cfg["months"] else ""
        print(f"{inv.start_local.isna().sum()} files have no time in their name, so each counts as its own "
              f"night.{note}")
    print(summary.to_string())
    return inv


# ─── Sampling segments ───────────────────────────────────────────────────────

def _existing(cfg: dict) -> pd.DataFrame:
    seg_csv = _dir(cfg) / SEGMENTS_CSV
    return (pd.read_csv(seg_csv, dtype={"night": str}) if seg_csv.exists()
            else pd.DataFrame(columns=SEGMENT_COLUMNS))


def _pick_spread(items: list, k: int, rng: np.random.Generator) -> list:
    """k items from an ordered list: split it into k equal groups and pick one at random from each."""
    if k <= 0:
        return []
    if len(items) <= k:
        return list(items)
    return [items[rng.choice(g)] for g in np.array_split(np.arange(len(items)), k)]


def _secs(t) -> np.ndarray:
    """Local clock times as seconds (NaN for no time), whatever the datetime resolution."""
    return np.asarray((t - pd.Timestamp(0)) / pd.Timedelta(seconds=1), float)


def _far(x: np.ndarray, taken, spacing: float) -> np.ndarray:
    """True where x is at least `spacing` from every value in `taken`."""
    taken = np.sort(np.asarray(taken, float))
    if not len(taken):
        return np.ones(len(x), bool)
    i = np.searchsorted(taken, x)
    return ((np.abs(x - taken[np.maximum(i - 1, 0)]) >= spacing)
            & (np.abs(taken[np.minimum(i, len(taken) - 1)] - x) >= spacing))


def _nights(files: pd.DataFrame, seg_len: float, spacing: float, taken: dict, cfg: dict) -> dict:
    """Every eligible whole-second clip start at one site, by night: {night: [(file index, offsets, times)]}.

    A start is eligible if the clip fits in the file, its local time is inside HOURS and
    MONTHS, and it is at least `spacing` from earlier clips (`taken`). Times are seconds
    on the local clock, so clips in neighbouring files keep their distance too. A file
    with no time is its own night, with times None. Nights come in date order.
    """
    out = {}
    for i, f in enumerate(files.itertuples()):
        o = np.arange(0, int(np.floor(f.duration_s - seg_len)) + 1)  # empty if the file is too short
        if pd.isna(f.start_local):
            o = o[_far(o, taken["offsets"].get(f.recording, []), spacing)]
            if len(o):
                out[f"file-{f.recording}"] = [(i, o, None)]
            continue
        t = f.start_local + pd.to_timedelta(o, unit="s")
        keep = _far(_secs(t), taken["times"], spacing)
        if cfg["hours"]:
            keep &= np.isin(t.hour, cfg["hours"])
        if cfg["months"]:
            keep &= np.isin(t.month, cfg["months"])
        o, t = o[keep], t[keep]
        # A file can run past night_starts_at, so split it where the night changes
        night = (t - pd.Timedelta(hours=cfg["night_starts_at"])).normalize()
        for part in np.split(np.arange(len(o)), np.flatnonzero(np.diff(night.asi8)) + 1):
            if len(part):
                out.setdefault(f"{night[part[0]]:%Y-%m-%d}", []).append((i, o[part], _secs(t[part])))
    return dict(sorted(out.items()))


def _sample_night(pieces: list, n: int, spacing: float, done: list, rng: np.random.Generator) -> list:
    """Up to n clips in one night, as (stratum, file index, offset).

    The night's eligible starts, pooled across its files in time order, are split into
    n equal strata, and one start is drawn at random from each. Each draw rules out the
    starts within `spacing` of it, as do this round's clips in other nights (`done`,
    clock times), so a stratum with nothing left gives no clip.
    """
    fi = np.concatenate([np.full(len(o), i) for i, o, _ in pieces])
    off = np.concatenate([o for _, o, _ in pieces])
    t = np.concatenate([np.full(len(o), np.nan) if ts is None else ts for _, o, ts in pieces])
    free = np.isnan(t) | _far(t, done, spacing)
    chosen = []
    for s, idx in enumerate(np.array_split(np.arange(len(off)), n), start=1):
        idx = idx[free[idx]]
        if not len(idx):
            continue
        c = rng.choice(idx)
        chosen.append((s, int(fi[c]), int(off[c])))
        free &= ~(((fi == fi[c]) & (np.abs(off - off[c]) < spacing)) | (np.abs(t - t[c]) < spacing))
    return chosen


def _check_segments(seg: pd.DataFrame, spacing: float) -> None:
    dups = seg.id[seg.id.duplicated()]
    if len(dups):
        raise ValueError(f"Duplicate clip IDs, e.g. {dups.iloc[0]}")
    for (site, rec), g in seg.groupby(["site", "recording"]):
        d = np.diff(np.sort(g.offset_s.to_numpy(float)))
        if (d < spacing).any():
            raise ValueError(f"Clips closer than {spacing:g} s in {site}/{rec}")
    for site, g in seg.groupby("site"):
        d = pd.to_datetime(g.local_time).dropna().sort_values().diff().dt.total_seconds()
        if (d < spacing).any():
            raise ValueError(f"Clips closer than {spacing:g} s apart in time at {site}")


def _unlabeled(cfg: dict, seg: pd.DataFrame) -> int:
    """How many of these segments have no answer yet."""
    return int((~seg.id.isin(_load_labels(_label_files(cfg)).id)).sum())


def sample_segments(cfg: dict, seg_old: pd.DataFrame, inv: pd.DataFrame) -> pd.DataFrame:
    """Sample the next round of clips at every site, cut them, and add them to segments.csv."""
    d = _dir(cfg)
    rnd = int(seg_old["round"].max()) + 1 if len(seg_old) else 1
    seg_len, per_night, cap = cfg["segment_seconds"], cfg["segments_per_night"], cfg["max_segments_per_site"]
    spacing = seg_len + cfg["min_gap_seconds"]

    rows, summary, capped = [], [], []
    for site, files in inv.groupby("site"):
        files = files.reset_index(drop=True)  # already in time (or file-name) order
        old = seg_old[seg_old.site == site]
        k = min(cfg["nights_per_site"], (cap - len(old)) // per_night)
        if k <= 0:
            capped.append(site)
            continue
        taken = {"offsets": {r: g.offset_s.astype(int).tolist() for r, g in old.groupby("recording")},
                 "times": _secs(pd.to_datetime(old.local_time).dropna())}
        nights = _nights(files, seg_len, spacing, taken, cfg)
        rng = np.random.default_rng([cfg["seed"], rnd, zlib.crc32(site.encode())])
        # Unsampled nights first; nights from earlier rounds only if there aren't enough
        picked = _pick_spread([n for n in nights if n not in set(old.night)], k, rng)
        picked += _pick_spread([n for n in nights if n in set(old.night)], k - len(picked), rng)
        done, got = [], 0  # clock times of this round's clips at the site
        for night in picked:
            for s, i, off in _sample_night(nights[night], per_night, spacing, done, rng):
                f = files.iloc[i]
                sid = SEP.join([cfg["dataset_name"], f.site, f.recording, f"s{off:06d}"])
                t = (f.start_local + pd.Timedelta(seconds=off)) if pd.notna(f.start_local) else pd.NaT
                if pd.notna(t):
                    done.append(_secs(t))
                rows.append({
                    "id": sid, "path": f"{CLIP_DIR}/{f.site}/{sid}.flac",  # relative to exports/<dataset_name>/
                    "start_time": 0.0, "end_time": float(seg_len), "source": cfg["dataset_name"],
                    "site": f.site, "recording": f.recording, "source_path": f.source_path, "offset_s": off,
                    "local_time": t, "night": night, "stratum": s, "sample_rate": f.sample_rate, "round": rnd})
                got += 1
        summary.append({"site": site, "eligible_nights": len(nights), "nights": len(picked),
                        "clips": got, "asked": k * per_night})
    if capped:
        print(f"Reached max_segments_per_site ({cap}): {', '.join(capped)}")
    new = pd.DataFrame(rows, columns=[c for c in SEGMENT_COLUMNS if c != "seq"])
    if not len(new) and not summary:
        return seg_old  # every site is full
    if not len(new) and rnd == 1:
        raise RuntimeError("No clips could be sampled. Check SITES, HOURS and MONTHS.")
    if not len(new):
        print(f"Round {rnd}: no audio left in HOURS and MONTHS away from earlier clips. "
              f"Set ROUNDS back to {rnd - 1}.")
        return seg_old
    new = new.sort_values(["site", "local_time", "source_path", "offset_s"]).reset_index(drop=True)
    start_seq = int(seg_old.seq.max()) + 1 if len(seg_old) else 1
    new.insert(0, "seq", range(start_seq, start_seq + len(new)))
    all_seg = pd.concat([seg_old, new], ignore_index=True) if len(seg_old) else new
    _check_segments(all_seg, spacing)

    # Clips first: if cutting stops halfway, segments.csv is unchanged and a rerun picks the same segments.
    new_src = new.assign(audio_file=[(Path(cfg["audio_folder"]) / p).as_posix() for p in new.source_path],
                         duration_s=float(seg_len), clip_file=[(d / p).as_posix() for p in new.path])
    cut_clips(new_src, src="audio_file", start="offset_s", duration="duration_s", dest="clip_file")
    all_seg.to_csv(d / SEGMENTS_CSV, index=False)

    per_site = pd.DataFrame(summary).set_index("site")
    print(f"Round {rnd}: added {len(new)} clips. {len(all_seg)} clips in {d / SEGMENTS_CSV}.")
    print(per_site.drop(columns="asked").to_string())
    if (per_site.clips < per_site.asked).any():
        print(f"Fewer clips than asked where a site has fewer than {cfg['nights_per_site']} nights with "
              f"audio in HOURS and MONTHS, or a night has too little audio.")
    return all_seg


# ─── Clips ───────────────────────────────────────────────────────────────────

def cut_clips(table: pd.DataFrame, src: str, start: str, duration: str, dest: str,
              overwrite: bool = False) -> None:
    """Cut one clip per row: `duration` seconds of `src` from `start`, saved as FLAC at `dest`.

    Keeps the original sample rate and channels. Existing clips are skipped.
    """
    made = skipped = 0
    for s, t0, dur, out in table[[src, start, duration, dest]].itertuples(index=False):
        out = Path(out)
        if out.exists() and not overwrite:
            skipped += 1
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        with sf.SoundFile(s) as f:
            sr = f.samplerate
            f.seek(int(round(float(t0) * sr)))
            n = int(round(float(dur) * sr))
            data = f.read(n, dtype="float32", always_2d=True)
            subtype = "PCM_24" if f.subtype in HIGH_RES_SUBTYPES else "PCM_16"
        if len(data) < n:
            print(f"Short clip ({len(data) / sr:.2f} s): {out}")
        tmp = out.with_name(out.stem + ".part.flac")
        sf.write(tmp, data, sr, format="FLAC", subtype=subtype)
        tmp.replace(out)
        made += 1
    print(f"Clips: {made} written, {skipped} already there")


# ─── Labels ──────────────────────────────────────────────────────────────────

def _load_labels(files: list) -> pd.DataFrame:
    """These annotator output files, keeping each annotator's latest answer per segment."""
    parts = []
    for p in files:
        try:
            df = pd.read_csv(p, dtype=str)
        except pd.errors.EmptyDataError:
            continue
        if "annotator" not in df:
            df["annotator"] = Path(p).stem.split("_")[-1]
        parts.append(df)
    if not parts:
        return pd.DataFrame(columns=["id", "annotator", "answer"] + LABEL_COLUMNS)
    lab = pd.concat(parts, ignore_index=True)
    lab = lab.drop_duplicates(["id", "annotator"], keep="last")  # edits are appended
    for c in LABEL_COLUMNS:
        if c not in lab:
            lab[c] = np.nan
    lab["frogs"] = lab.frogs.apply(_tags)
    lab["unsure"] = lab.unsure.eq("yes")
    lab["answer"] = np.select([lab.unsure, lab.frogs.str.len() > 0], ["unsure", "frog"], "no frog")  # blank = no frog
    return lab


def _tags(cell) -> list:
    """A multiselect cell (a JSON list in the CSV) as a list of tags."""
    if not isinstance(cell, str) or not cell.strip():
        return []
    try:
        tags = json.loads(cell)
    except json.JSONDecodeError:
        return [cell]
    return [str(t) for t in tags] if isinstance(tags, list) else [str(tags)]


def _label_issues(seg: pd.DataFrame, lab: pd.DataFrame) -> pd.DataFrame:
    issues = []
    for r in lab.itertuples():
        if r.id not in set(seg.id):
            issues.append((r.id, r.annotator, "label for a clip not in segments.csv"))
    return pd.DataFrame(issues, columns=["id", "annotator", "issue"])


def check_labels(cfg: dict) -> pd.DataFrame:
    """Show labeling progress per site and return a table of rows to fix."""
    seg = pd.read_csv(_dir(cfg) / SEGMENTS_CSV)
    lab = _load_labels(_label_files(cfg))
    issues = _label_issues(seg, lab)

    first = lab.drop_duplicates("id")[["id", "answer"]]
    m = seg[["id", "site"]].merge(first, on="id", how="left")
    prog = (m.assign(answer=m.answer.fillna("not labeled"))
             .pivot_table(index="site", columns="answer", values="id", aggfunc="size", fill_value=0))
    prog.insert(0, "clips", prog.sum(axis=1))
    print(f"{lab.annotator.nunique()} annotator(s), {first.id.isin(seg.id).sum()} of {len(seg)} clips labeled")
    print(prog.to_string())
    if "not labeled" not in prog and prog.get("frog", pd.Series(0)).sum() == 0 and len(lab):
        print("\nNo frogs in any clip so far. You can add a round of clips with ROUNDS.")
    if len(issues):
        print(f"\n{len(issues)} answers to fix (find the id in the annotator's table):")
        print(issues.to_string(index=False))
    else:
        print("\nNo problems found.")
    return issues


# ─── Collaborator steps ──────────────────────────────────────────────────────

def sample(cfg: dict) -> None:
    """Add a round of clips while there are fewer than ROUNDS, or reuse the clips there are.

    A round is added only once every clip in the one before is labeled, so a run adds at most
    one, and rerunning never adds clips by accident. The audio folder is only read to add a round.
    """
    d = _dir(cfg)
    seg = _existing(cfg)
    _check_lock(cfg, have_segments=len(seg) > 0)
    last = int(seg["round"].max()) if len(seg) else 0
    if last:
        print(f"{len(seg)} clips from round{'s 1-' if last > 1 else ' '}{last} in {d / SEGMENTS_CSV}.")
    if last >= cfg["rounds"]:
        return
    if last:
        todo = _unlabeled(cfg, seg[seg["round"] == last])
        if todo:
            print(f"Round {last + 1} will be added once the {todo} unlabeled clips in round {last} are labeled.")
            return
        if "night" not in seg:
            raise RuntimeError(f"{d / SEGMENTS_CSV} was sampled with an older design. Use a new DATASET_NAME to start over.")
    if not Path(cfg["audio_folder"]).is_dir():
        raise ValueError(f"Fix AUDIO_FOLDER: folder not found: "
                         f"{Path(cfg['audio_folder']).resolve()}")
    sample_segments(cfg, seg, build_inventory(cfg))


# ─── Export (collaborator) ───────────────────────────────────────────────────

def export_source(cfg: dict, force: bool = False) -> None:
    """Once every clip is labeled, zip exports/<dataset_name>/ into exports/<dataset_name>_<date>.zip.

    Until then it only shows progress. The new zip replaces earlier ones for this dataset.
    """
    issues = check_labels(cfg)
    d = _dir(cfg)
    seg = pd.read_csv(d / SEGMENTS_CSV)
    todo = _unlabeled(cfg, seg)
    if len(issues) and not force:
        print("Fix the answers above, then run this cell again.")
        return
    if todo and not force:
        print(f"{todo} clips still need labels. Label them, then run this cell again.")
        return

    try:
        from importlib.metadata import version
        jb = version("jupyter-bioacoustic")
    except Exception:
        jb = "unknown"
    info = yaml.safe_load((d / LOCK_YAML).read_text())
    info.update(exported=date.today().isoformat(), jupyter_bioacoustic=jb, segments=len(seg),
                labeled=len(seg) - todo)
    (d / LOCK_YAML).write_text(yaml.safe_dump(info, sort_keys=False))

    zip_path = Path(shutil.make_archive(str(EXPORTS_DIR / f"{d.name}_{date.today():%Y%m%d}"),
                                        "zip", root_dir=EXPORTS_DIR, base_dir=d.name)).resolve()
    # Only this dataset's zips: name_YYYYMMDD.zip, so dataset "ucb" never deletes "ucb_ponds_<date>.zip"
    ours = re.compile(rf"{re.escape(d.name)}_\d{{8}}\.zip")
    old = [p for p in EXPORTS_DIR.glob("*.zip") if ours.fullmatch(p.name) and p.resolve() != zip_path]
    for p in old:
        p.unlink()
    print(f"Send this file: {zip_path}" + (f" (replaces {', '.join(p.name for p in old)})" if old else ""))


# ─── Project lead ────────────────────────────────────────────────────────────

def ingest_source(path: str, dataset_root: str = "dataset") -> Path:
    """Check a received zip (or folder) and copy it into dataset/sources/<dataset_name>/.

    Re-sending is safe: new clips are added, and labels and segments.csv are replaced.
    """
    root = Path(dataset_root)
    with tempfile.TemporaryDirectory() as tmp:
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as z:
                z.extractall(tmp)
            tops = [p for p in Path(tmp).iterdir() if p.is_dir()]
            if len(tops) != 1:
                raise ValueError("The zip should contain exactly one folder")
            src_dir = tops[0]
        else:
            src_dir = Path(path)

        missing = [f for f in ("source.yaml", "segments.csv", "clips") if not (src_dir / f).exists()]
        if missing:
            raise ValueError(f"Missing from {path}: {', '.join(missing)}")
        info = yaml.safe_load((src_dir / "source.yaml").read_text())
        name = info["dataset_name"]
        seg = pd.read_csv(src_dir / "segments.csv")
        problems = []
        if seg.id.duplicated().any():
            problems.append("duplicate clip IDs")
        if not seg.id.str.startswith(name + SEP).all():
            problems.append(f"IDs that don't start with '{name}{SEP}'")
        no_clip = [p for p in seg.path if not (src_dir / p).exists()]
        if no_clip:
            problems.append(f"{len(no_clip)} clips without an audio file, e.g. {no_clip[0]}")
        lab = _load_labels(sorted((src_dir / "labels").glob("*.csv")))
        if (~lab.id.isin(seg.id)).any():
            problems.append("labels for clips not in segments.csv")
        if problems:
            raise ValueError(f"{name}: " + "; ".join(problems))

        dest = root / "sources" / name
        if (dest / "source.yaml").exists():
            old = yaml.safe_load((dest / "source.yaml").read_text())
            if old.get("data_owner") != info.get("data_owner"):
                raise ValueError(f"A dataset named '{name}' already exists from {old.get('data_owner')!r}. "
                                 "Ask the sender to choose a different DATASET_NAME.")
        shutil.copytree(src_dir / "clips", dest / "clips", dirs_exist_ok=True)
        if (dest / "labels").exists():
            shutil.rmtree(dest / "labels")
        shutil.copytree(src_dir / "labels", dest / "labels")
        for f in ("segments.csv", "source.yaml"):
            shutil.copy2(src_dir / f, dest / f)
    print(f"{name}: {len(seg)} clips, {lab.id.nunique()} labeled, "
          f"{lab.annotator.nunique()} annotator(s) -> {dest}")
    return dest


def _species_codes(species_csv: str) -> dict:
    sp = pd.read_csv(species_csv)
    codes = dict(zip(sp.common_name, sp.code))
    return codes


def _kappa(a: pd.Series, b: pd.Series) -> float:
    cats = sorted(set(a) | set(b))
    po = (a.to_numpy() == b.to_numpy()).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in cats)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def build_dataset(dataset_root: str = "dataset", species_csv: str = "config/species.csv") -> pd.DataFrame:
    """Merge every received source into one table of labeled clips.

    Writes dataset/build/v<date>/: segments.csv, labels.csv (every answer from every
    annotator), clips.csv (one row per usable clip, with species columns) and
    review.csv (unsure answers and disagreements between annotators).
    """
    root = Path(dataset_root)

    segs, labs = [], []
    for d in sorted((root / "sources").iterdir()):
        s = pd.read_csv(d / "segments.csv")
        s["clip_path"] = [f"sources/{d.name}/{p}" for p in s.path]
        segs.append(s)
        labs.append(_load_labels(sorted((d / "labels").glob("*.csv"))))
    seg = pd.concat(segs, ignore_index=True)
    lab = pd.concat(labs, ignore_index=True)
    lab = lab[lab.id.isin(seg.id)]

    codes = _species_codes(species_csv)
    status = {"frog": "positive", "no frog": "negative", "unsure": "unsure"}
    lab["status"] = lab.answer.map(status)
    lab["species"] = lab.frogs.apply(lambda t: tuple(sorted({codes.get(v, v) for v in t})))

    # Agreement on double-labeled segments (answer only; species are checked below)
    pairs = lab.groupby("id").filter(lambda g: len(g) > 1).groupby("id").head(2)
    if len(pairs):
        a = pairs.groupby("id").nth(0).set_index("id").status
        b = pairs.groupby("id").nth(1).set_index("id").status.reindex(a.index)
        agreement = (f"Double-labeled: {len(a)} clips. Same answer: {(a == b).mean():.0%} "
                     f"(kappa {_kappa(a, b):.2f})")

    def consensus(g):
        if g.status.nunique() == 1 and g.species.nunique() == 1:
            return g.iloc[0][["status", "species"]]
        return pd.Series({"status": "disagreement", "species": ()})

    con = lab.groupby("id").apply(consensus, include_groups=False).reset_index()
    if len(pairs):
        full = (~con[con.id.isin(a.index)].status.eq("disagreement")).mean()
        print(f"{agreement}. Same answer and species: {full:.0%}")
    clips = seg.merge(con, on="id", how="inner")
    clips["site_key"] = clips.source + SEP + clips.site

    all_codes = sorted({c for sp in clips.species for c in sp})
    for c in all_codes:
        clips[f"sp_{c}"] = clips.species.apply(lambda sp, c=c: int(c in sp))
    clips["species"] = clips.species.apply(lambda sp: ";".join(sp))

    out = root / "build" / f"v{date.today():%Y%m%d}"
    out.mkdir(parents=True, exist_ok=True)
    seg.to_csv(out / "segments.csv", index=False)
    lab.assign(species=lab.species.apply(";".join), frogs=lab.frogs.apply(";".join)).to_csv(
        out / "labels.csv", index=False)
    usable = clips[clips.status.isin(["positive", "negative"])]
    keep = ["id", "clip_path", "source", "site", "site_key", "round", "status", "species"] + [
        f"sp_{c}" for c in all_codes]
    usable[keep].to_csv(out / "clips.csv", index=False)
    clips[clips.status.isin(["unsure", "disagreement"])][["id", "clip_path", "status", "source", "site"]].to_csv(
        out / "review.csv", index=False)
    (out / "build_info.yaml").write_text(yaml.safe_dump(
        {"built": datetime.now().isoformat(timespec="seconds"), "sources": sorted(seg.source.unique()),
         "species_csv": species_csv}, sort_keys=False))

    print(f"{len(usable)} clips -> {out}/clips.csv  ({(clips.status == 'unsure').sum()} unsure, "
          f"{(clips.status == 'disagreement').sum()} disagreements in review.csv)")
    print(usable.pivot_table(index="source", columns="status", values="id",
                             aggfunc="size", fill_value=0).to_string())
    return usable[keep]
