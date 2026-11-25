from fractions import Fraction


def _load_audio(path, rate):
    import soundfile
    from scipy.signal import resample_poly

    audio, source_rate = soundfile.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if source_rate != rate:
        ratio = Fraction(rate, source_rate)
        audio = resample_poly(audio, ratio.numerator, ratio.denominator)
    return audio


def _load_video(path, max_frames):
    from transformers.video_utils import load_video
    import numpy as np

    def frame_indices(metadata, **kwargs):
        total = metadata.total_num_frames
        if not total:
            raise ValueError(f"Could not determine the frame count for {path}")
        return np.linspace(0, total - 1, num=min(max_frames, total), dtype=int)

    frames, metadata = load_video(path, backend="pyav", sample_indices_fn=frame_indices)
    indices = metadata.frames_indices
    stride = (indices[-1] - indices[0]) / (len(indices) - 1) if len(indices) > 1 else 1
    return frames, float(metadata.fps) / stride
