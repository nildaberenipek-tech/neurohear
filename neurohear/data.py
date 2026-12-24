"""LibriSpeech clips from the Hugging Face parquet files (see scripts/get_data.sh)."""
import io

import pyarrow.parquet as pq
import soundfile as sf


def read_clips(path):
    """Yield (audio at 16 kHz, transcript, speaker id) for each clip in a file."""
    table = pq.ParquetFile(path)
    for batch in table.iter_batches(64, columns=["audio", "text", "speaker_id"]):
        for row in batch.to_pylist():
            audio, fs = sf.read(io.BytesIO(row["audio"]["bytes"]))
            assert fs == 16000
            yield audio, row["text"], row["speaker_id"]
