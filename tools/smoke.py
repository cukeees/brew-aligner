"""Build check: time a short spoken clip on the processor and make sure the words land in order."""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aligner.pipeline import align_song
from aligner.export import build_json

wav, text = sys.argv[1], open(sys.argv[2], encoding="utf-8").read()
t0 = time.time()
res = align_song(wav, text, isolate=True)
js = build_json(res.lines, include_sections=False)
words = [w for ln in res.lines for w in getattr(ln, "words", [])]
print("took %.1f s, %d words, %.1f s of audio" % (time.time() - t0, len(words), res.duration))
print(json.dumps(js)[:600])
ok = [w for w in words if getattr(w, "end", 0) > getattr(w, "start", 0) >= 0]
starts = [w.start for w in ok]
assert len(words) >= 10, "too few words"
assert len(ok) >= 0.8 * len(words), "only %d of %d words got a time" % (len(ok), len(words))
assert starts == sorted(starts), "words are out of order"
assert starts[-1] - starts[0] > 2, "all words landed on one spot"
print("SMOKE OK")
