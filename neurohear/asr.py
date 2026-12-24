"""Word error rate from a speech recogniser, used as a stand-in listener."""
import re

import jiwer
import numpy as np
from faster_whisper import WhisperModel


def words(text):
    return re.sub(r"[^a-z' ]", " ", text.lower()).split()


class Listener:
    def __init__(self, model="small.en", threads=1):
        self.model = WhisperModel(model, compute_type="int8", cpu_threads=threads)

    def transcribe(self, x):
        segments, _ = self.model.transcribe(
            np.asarray(x, dtype=np.float32), beam_size=1, temperature=0.0,
            language="en", condition_on_previous_text=False, without_timestamps=True)
        return " ".join(s.text.strip() for s in segments)

    def errors(self, x, transcript):
        """(wrong words, total words). Wrong is capped at total, since invented
        sentences would otherwise count for more than hearing nothing."""
        truth, heard = words(transcript), words(self.transcribe(x))
        if not heard:
            return len(truth), len(truth)
        out = jiwer.process_words(" ".join(truth), " ".join(heard))
        wrong = out.substitutions + out.deletions + out.insertions
        return min(wrong, len(truth)), len(truth)
