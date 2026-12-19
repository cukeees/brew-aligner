"""Command line: align a song to lyrics and write jwv-lyrics JSON.

  python align.py song.mp3 --genius https://genius.com/Artist-song-lyrics
  python align.py song.wav --lyrics my_lyrics.txt
"""
import argparse
import os
import sys

from aligner.export import build_json, build_lrc, save_json
from aligner.genius import GeniusError, fetch_lyrics
from aligner.pipeline import align_song


def main():
    p = argparse.ArgumentParser(description="Word-by-word lyric aligner (English)")
    p.add_argument("audio", help="MP3, WAV or M4A file")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--genius", help="Genius song link")
    src.add_argument("--lyrics", help="Text file with the lyrics")
    p.add_argument("--out", help="Output JSON path (default: <song>-lyrics.json next to the song)")
    p.add_argument("--no-isolate", action="store_true", help="Skip vocal separation (only for a cappella / vocal stems)")
    p.add_argument("--no-sections", action="store_true", help="Leave out [Chorus]/[Verse] tags")
    p.add_argument("--skip-parentheses", action="store_true", help="Drop (ad-libs in brackets) from the lyrics")
    p.add_argument("--lrc", action="store_true", help="Also write an enhanced .lrc file")
    a = p.parse_args()

    title = ""
    if a.genius:
        try:
            title, text, note = fetch_lyrics(a.genius, os.path.basename(a.audio))
        except GeniusError as e:
            sys.exit(f"Error: {e}")
        print(f"Got lyrics for: {title}" + ("" if note == "Genius" else f"  ({note})"))
    else:
        with open(a.lyrics, encoding="utf-8") as f:
            text = f.read()

    res = align_song(a.audio, text, isolate=not a.no_isolate,
                     skip_parentheses=a.skip_parentheses)
    out = a.out or os.path.splitext(a.audio)[0] + "-lyrics.json"
    save_json(build_json(res.lines, include_sections=not a.no_sections), out)
    print(f"Saved {out}")
    if a.lrc:
        lrc = os.path.splitext(out)[0] + ".lrc"
        with open(lrc, "w", encoding="utf-8") as f:
            f.write(build_lrc(res.lines, title))
        print(f"Saved {lrc}")
    if res.warnings:
        print("\nWorth checking:")
        print("\n".join(res.warnings))


if __name__ == "__main__":
    main()
