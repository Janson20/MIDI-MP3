"""
快速测试脚本：生成测试 MIDI + 测试音频样本，验证 midi_to_wav.py 的完整流程。
"""

import numpy as np
import mido
import soundfile as sf
import os

test_dir = os.path.dirname(os.path.abspath(__file__))

# ====== 生成测试 MP3 样本（用 WAV 代替，librosa 都能读） ======
sr = 44100
duration = 1.0  # 1 秒
t = np.linspace(0, duration, int(sr * duration), endpoint=False)
# 生成一个 C4 (261.63 Hz) 的正弦波，带衰减
freq = 261.63
sample = np.sin(2 * np.pi * freq * t) * np.exp(-t * 3)
sample = sample.astype(np.float32) * 0.8

sample_path = os.path.join(test_dir, "test_sample.wav")
sf.write(sample_path, sample, sr)
print(f"测试样本已生成: {sample_path}")

# ====== 生成测试 MIDI 文件（C大调音阶 + 一个和弦） ======
mid = mido.MidiFile()
track = mido.MidiTrack()
mid.tracks.append(track)

track.name = "TestTrack"
track.append(mido.MetaMessage('set_tempo', tempo=mido.bpm2tempo(120)))

# C 大调音阶: C4 D4 E4 F4 G4 A4 B4 C5
notes = [60, 62, 64, 65, 67, 69, 71, 72]
ticks_per_note = 480  # 一拍 = 480 ticks

for note in notes:
    track.append(mido.Message('note_on', note=note, velocity=100, time=0))
    track.append(mido.Message('note_off', note=note, velocity=0, time=ticks_per_note))

# 加一个 C 大三和弦 (C4 E4 G4)
track.append(mido.Message('note_on', note=60, velocity=90, time=0))
track.append(mido.Message('note_on', note=64, velocity=90, time=0))
track.append(mido.Message('note_on', note=67, velocity=90, time=0))
track.append(mido.Message('note_off', note=60, velocity=0, time=ticks_per_note * 2))
track.append(mido.Message('note_off', note=64, velocity=0, time=0))
track.append(mido.Message('note_off', note=67, velocity=0, time=0))

midi_path = os.path.join(test_dir, "test_song.mid")
mid.save(midi_path)
print(f"测试 MIDI 已生成: {midi_path}")

# ====== 运行主脚本 ======
print("\n" + "=" * 60)
print("开始测试渲染...")
print("=" * 60)

import subprocess
result = subprocess.run(
    ["python", os.path.join(test_dir, "midi_to_wav.py"),
     midi_path, sample_path, "-o", test_dir],
    capture_output=True, text=True, encoding='utf-8', errors='replace'
)
try:
    print(result.stdout)
except UnicodeEncodeError:
    print(result.stdout.encode('utf-8', errors='replace').decode('ascii', errors='replace'))
if result.stderr:
    try:
        print("STDERR:", result.stderr[-500:] if len(result.stderr) > 500 else result.stderr)
    except UnicodeEncodeError:
        pass
print(f"Exit code: {result.returncode}")

# 检查输出
output_wav = os.path.join(test_dir, "test_song_TestTrack.wav")
if os.path.isfile(output_wav):
    import librosa
    audio, _ = librosa.load(output_wav, sr=None, mono=True)
    dur = len(audio) / sr
    print(f"\n输出文件验证通过: {output_wav}")
    print(f"  时长: {dur:.2f}s | 采样率: {sr} Hz | 峰值: {np.max(np.abs(audio)):.3f}")
else:
    print(f"\n错误: 输出文件未生成: {output_wav}")
