"""English wav2vec2 CTC model -> per-frame letter probabilities."""
from __future__ import annotations

import numpy as np

DEFAULT_MODEL = "facebook/wav2vec2-large-960h-lv60-self"
SR = 16000
HOP = 320  # wav2vec2 produces one frame every 20 ms


class CharModel:
    def __init__(self, name: str = DEFAULT_MODEL, device: str | None = None, log=print):
        import torch
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        log(f"Loading English speech model on {self.device} (first run downloads ~1.2 GB)...")
        self.processor = Wav2Vec2Processor.from_pretrained(name)
        self.model = Wav2Vec2ForCTC.from_pretrained(name).to(self.device).eval()
        vocab = self.processor.tokenizer.get_vocab()
        self.vocab = {k.upper(): v for k, v in vocab.items() if len(k) == 1}
        self.blank = self.processor.tokenizer.pad_token_id
        self.sep = vocab.get("|")

    def log_probs(self, wav: np.ndarray, window: float = 30.0, context: float = 2.0):
        """Return (T x V log-probs, seconds per frame), processing in overlapping chunks."""
        torch = self.torch
        n = len(wav)
        win, ctx = int(window * SR), int(context * SR)
        out = []
        for start in range(0, n, win):
            stop = min(start + win, n)
            lo, hi = max(0, start - ctx), min(n, stop + ctx)
            seg = wav[lo:hi]
            if len(seg) < SR:
                seg = np.pad(seg, (0, SR - len(seg)))
            inputs = self.processor(seg, sampling_rate=SR, return_tensors="pt").input_values
            with torch.no_grad():
                logits = self.model(inputs.to(self.device)).logits[0]
                lp = torch.log_softmax(logits.float(), dim=-1).cpu().numpy()
            k0 = int(round((start - lo) / HOP))
            k1 = min(lp.shape[0], k0 + int(round((stop - start) / HOP)))
            out.append(lp[k0:k1])
        lp = np.concatenate(out, axis=0)
        return lp, (n / SR) / lp.shape[0]
