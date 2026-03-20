#!/usr/bin/env python3
"""
batch_voice_waveform_radio.py

Processes a folder of videos:
    1. Extract audio
    2. Remove silence
    3. Apply old-time radio filter
    4. Generate a rolling RED waveform video (no spectrogram)

Usage:
    python batch_voice_waveform_radio.py input_folder output_folder
"""

import os
import sys
import numpy as np
import librosa
from moviepy.editor import VideoFileClip, VideoClip, AudioFileClip
from pydub import AudioSegment, silence
import matplotlib.pyplot as plt


# -------------------------------------------------
# OLD-TIME RADIO FILTER
# -------------------------------------------------
def apply_old_radio_filter(input_wav, output_wav):
    from pydub import AudioSegment
    import numpy as np

    print("📻 Applying old-time radio filter...")

    audio = AudioSegment.from_wav(input_wav)

    # 1. Band-limit frequencies
    audio = audio.high_pass_filter(300)
    audio = audio.low_pass_filter(3000)

    # 2. Add midrange warmth
    mid = AudioSegment.sine(1200, duration=len(audio)).apply_gain(-25)
    audio = audio.overlay(mid)

    # 3. Soft clipping distortion
    samples = np.array(audio.get_array_of_samples()).astype(np.float32)
    samples /= np.max(np.abs(samples))
    samples = np.tanh(samples * 3.0)
    samples = (samples * 32767).astype(np.int16)

    audio = audio._spawn(samples.tobytes())

    # 4. Add light static
    noise = AudioSegment.white_noise(duration=len(audio)).apply_gain(-35)
    audio = audio.overlay(noise)

    audio.export(output_wav, format="wav")
    return output_wav


# -------------------------------------------------
# AUDIO EXTRACTION
# -------------------------------------------------
def extract_audio(video_path, out_wav):
    print("🎧 Extracting audio...")
    clip = VideoFileClip(video_path)
    clip.audio.write_audiofile(out_wav, fps=44100, codec="pcm_s16le",
                               verbose=False, logger=None)
    return out_wav


# -------------------------------------------------
# SILENCE REMOVAL
# -------------------------------------------------
def remove_silence(in_wav, out_wav, silence_thresh=-40, min_silence_len=400):
    print("✂️ Removing silence...")
    audio = AudioSegment.from_wav(in_wav)

    chunks = silence.split_on_silence(
        audio,
        min_silence_len=min_silence_len,
        silence_thresh=silence_thresh,
        keep_silence=50
    )

    if not chunks:
        print("⚠️ No non-silent parts detected — using full audio.")
        audio.export(out_wav, format="wav")
        return out_wav

    cleaned = AudioSegment.empty()
    for c in chunks:
        cleaned += c

    cleaned.export(out_wav, format="wav")
    return out_wav


# -------------------------------------------------
# WAVEFORM FRAME FACTORY
# -------------------------------------------------
def make_waveform_frames(y, sr, duration, fps=30, window_size=1.5):
    import matplotlib
    matplotlib.use("Agg")

    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas

    fig = Figure(figsize=(12, 5), dpi=100)
    canvas = FigureCanvas(fig)
    ax = fig.add_subplot(111)

    # Precompute time axis


    t_axis = np.linspace(0, duration, len(y))

    # For rolling window
    samples_per_window = int(window_size * sr)

    def make_frame(t):
        ax.clear()
        fig.patch.set_facecolor("black")
        ax.set_facecolor("black")

        ax.set_title("Voice Waveform", color="white")
        ax.set_xlabel("Time (s)", color="white")
        ax.set_ylabel("Amplitude", color="white")

        # Rolling window
        start_time = max(0, t - window_size)
        end_time = min(duration, t + 0.05)

        mask = (t_axis >= start_time) & (t_axis <= end_time)

        if not np.any(mask):
            mask = slice(0, 10)

        ax.plot(
            t_axis[mask],
            y[mask],
            linewidth=2,
            color="red"
        )

        ax.set_xlim(start_time, end_time)
        ax.set_ylim(-1, 1)

        ax.tick_params(colors="white")
        for s in ax.spines.values():
            s.set_color("white")

        canvas.draw()
        frame = np.asarray(canvas.buffer_rgba())[:, :, :3]
        return frame

    return make_frame


# -------------------------------------------------
# PROCESS SINGLE VIDEO
# -------------------------------------------------
def process_video(video_path, output_path):
    print(f"\n🎬 Processing: {os.path.basename(video_path)}")

    raw = "__raw.wav"
    clean = "__clean.wav"
    radio = "__radio.wav"

    extract_audio(video_path, raw)
    remove_silence(raw, clean)
    apply_old_radio_filter(clean, radio)

    y, sr = librosa.load(radio, sr=None)
    duration = librosa.get_duration(y=y, sr=sr)
    print(f"⏱️ Final audio duration: {duration:.2f}s")

    # Normalize waveform for prettier display
    y = y / np.max(np.abs(y))

    make_frame = make_waveform_frames(y, sr, duration)

    clip = VideoClip(make_frame, duration=duration)
    clip = clip.set_audio(AudioFileClip(radio))

    clip.write_videofile(
        output_path,
        codec="libx264",
        audio_codec="aac",
        fps=30,
        threads=4,
        verbose=False,
        logger=None
    )

    print(f"✅ Saved: {output_path}")

    os.remove(raw)
    os.remove(clean)
    os.remove(radio)


# -------------------------------------------------
# PROCESS FOLDER
# -------------------------------------------------
def process_folder(input_folder, output_folder):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    video_exts = (".mp4", ".mov", ".avi", ".mkv", ".webm")

    videos = [
        v for v in os.listdir(input_folder)
        if v.lower().endswith(video_exts)
    ]

    if not videos:
        print("❌ No videos found in input folder.")
        return

    for v in videos:
        inp = os.path.join(input_folder, v)
        out = os.path.join(
            output_folder,
            os.path.splitext(v)[0] + "_waveform.mp4"
        )
        process_video(inp, out)


# -------------------------------------------------
# MAIN ENTRY POINT
# -------------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python batch_voice_waveform_radio.py input_folder output_folder")
        sys.exit(1)

    input_folder = sys.argv[1]
    output_folder = sys.argv[2]
    process_folder(input_folder, output_folder)