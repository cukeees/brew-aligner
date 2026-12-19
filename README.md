# Brew fast lyric timing

Word-by-word lyric timing for [Brew](https://cukees.com), run on your own PC.
Vocals are separated with Demucs, then the words are lined up with a wav2vec2 speech model.
About 20–30 seconds a song on an NVIDIA graphics card.

You don't install this by hand: tick **Fast lyric timing** in Brew's Windows setup.

- `aligner/` – the timing code
- `versions.txt` – the exact package versions the pack is built from
- `.github/workflows/pack.yml` – builds the pack (Python 3.12.10 + packages + models) on a Windows machine

Windows, NVIDIA graphics cards only.
