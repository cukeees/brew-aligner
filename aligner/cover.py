"""Pull the embedded album cover out of an MP3 / WAV / FLAC / M4A file."""
from __future__ import annotations

import io


def extract_cover(path: str):
    """Return a PIL Image of the embedded cover, or None if there isn't one."""
    try:
        import mutagen
        from PIL import Image
    except ImportError:
        return None
    try:
        f = mutagen.File(path)
    except Exception:
        return None
    if f is None:
        return None
    data = None
    tags = getattr(f, "tags", None)
    if tags is not None:
        try:
            for key in tags.keys():          # ID3 (MP3, WAV): APIC frames
                if str(key).startswith("APIC"):
                    data = tags[key].data
                    break
        except Exception:
            pass
        if data is None and "covr" in tags:  # MP4 / M4A
            data = bytes(tags["covr"][0])
    if data is None and getattr(f, "pictures", None):  # FLAC
        data = f.pictures[0].data
    if not data:
        return None
    try:
        return Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        return None


def song_label(path: str) -> str:
    """'Artist – Title' from tags, or the file name."""
    import os
    name = os.path.basename(path)
    try:
        import mutagen
        f = mutagen.File(path, easy=True)
        if f and f.tags:
            title = (f.tags.get("title") or [""])[0]
            artist = (f.tags.get("artist") or [""])[0]
            if title:
                return f"{artist} – {title}" if artist else title
    except Exception:
        pass
    return name
