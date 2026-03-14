"""
MIDI to WAV 渲染器 - 用 MP3 音色播放 MIDI 文件

原理:
    1. 加载 MP3 样本并自动检测其基准音高（也可手动指定）
    2. 解析 MIDI 文件中每个音轨的音符事件
    3. 对每个音符，根据目标音高与基准音高的差异，通过重采样实现变调
    4. 支持复音叠加（和弦），按力度调节音量
    5. 为每个音轨分别导出 WAV 文件

用法:
    python midi_to_wav.py input.mid sample.mp3 [-o output_dir] [-b base_note] [-sr 44100]

示例:
    python midi_to_wav.py song.mid piano_c4.mp3
    python midi_to_wav.py song.mid bell.mp3 -b 72 -o ./output
"""

import argparse
import os
import sys
import numpy as np
import mido
import librosa
import soundfile as sf

# Windows 控制台默认 GBK 编码，遇到特殊字符会崩溃；强制切换到 UTF-8
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass


# ============================================================
# 音高检测
# ============================================================

def detect_pitch(audio, sr):
    """自动检测音频样本的基准音高（基频），返回 MIDI 音符编号（浮点数）。

    使用 librosa 的 pyin 算法分析基频，取有效帧的中位数。
    """
    f0, voiced_flag, voiced_probs = librosa.pyin(
        audio,
        fmin=librosa.note_to_hz('C2'),
        fmax=librosa.note_to_hz('C7'),
        sr=sr
    )
    f0_valid = f0[~np.isnan(f0)]

    if len(f0_valid) == 0:
        print("  [警告] 无法自动检测音高，默认使用 C4 (MIDI 60)")
        return 60.0

    median_f0 = float(np.median(f0_valid))
    midi_note = float(librosa.hz_to_midi(median_f0))
    note_name = librosa.midi_to_note(int(round(midi_note)))
    print(f"  检测到基准音高: {note_name} (MIDI {midi_note:.1f}, {median_f0:.1f} Hz)")
    return midi_note


# ============================================================
# MIDI 解析
# ============================================================

def collect_tempo_changes(mid):
    """从 MIDI 文件的所有音轨中收集 tempo 变化事件。

    返回按 tick 排序的 [(tick, tempo_microseconds), ...] 列表。
    """
    tempo_changes = []
    for track in mid.tracks:
        current_tick = 0
        for msg in track:
            current_tick += msg.time
            if msg.type == 'set_tempo':
                tempo_changes.append((current_tick, msg.tempo))

    tempo_changes.sort(key=lambda x: x[0])

    # 确保从 tick=0 开始有初始 tempo（默认 120 BPM = 500000 微秒/拍）
    if not tempo_changes or tempo_changes[0][0] > 0:
        tempo_changes.insert(0, (0, 500000))

    return tempo_changes


def ticks_to_seconds(ticks, tempo_changes, ticks_per_beat):
    """将 MIDI tick 数转换为秒数，正确处理中途的 tempo 变化。"""
    seconds = 0.0
    remaining = ticks
    prev_tick = 0
    current_tempo = tempo_changes[0][1]

    for i in range(1, len(tempo_changes)):
        change_tick, new_tempo = tempo_changes[i]
        if change_tick >= ticks:
            break
        delta = change_tick - prev_tick
        if delta > 0 and remaining > 0:
            used = min(delta, remaining)
            seconds += used * current_tempo / (ticks_per_beat * 1_000_000)
            remaining -= used
        current_tempo = new_tempo
        prev_tick = change_tick

    # 剩余的 ticks
    if remaining > 0:
        seconds += remaining * current_tempo / (ticks_per_beat * 1_000_000)

    return seconds


def _load_midi_fallback(midi_path):
    """容错加载 MIDI 文件。

    某些 MIDI 文件包含超出标准范围的数据字节，即使 clip=True 也无法处理。
    这里用二进制层面修补：将所有非法的高位数据字节强制裁剪到 0-127。
    """
    import struct
    import io

    with open(midi_path, 'rb') as f:
        data = bytearray(f.read())

    # MIDI 文件结构：Header + Track chunks
    # 我们不改 header，只修补 track 数据中可能的非法字节
    # 策略：在 track 数据区域，对非 status byte 的数据字节做 & 0x7F
    pos = 0
    while pos < len(data) - 8:
        # 找 MTrk 标记
        if data[pos:pos+4] == b'MTrk':
            track_len = struct.unpack('>I', data[pos+4:pos+8])[0]
            track_start = pos + 8
            track_end = min(track_start + track_len, len(data))

            i = track_start
            while i < track_end:
                byte = data[i]
                if byte >= 0x80:
                    # status byte — 保留
                    if byte == 0xFF:
                        # Meta event: FF type length data...
                        if i + 2 < track_end:
                            i += 2  # skip FF + type
                            # 读变长长度
                            meta_len = 0
                            while i < track_end and data[i] & 0x80:
                                meta_len = (meta_len << 7) | (data[i] & 0x7F)
                                i += 1
                            if i < track_end:
                                meta_len = (meta_len << 7) | (data[i] & 0x7F)
                                i += 1
                            i += meta_len  # 跳过 meta 数据
                        else:
                            i += 1
                    elif byte in (0xF0, 0xF7):
                        # SysEx: F0/F7 length data...
                        i += 1
                        sysex_len = 0
                        while i < track_end and data[i] & 0x80:
                            sysex_len = (sysex_len << 7) | (data[i] & 0x7F)
                            i += 1
                        if i < track_end:
                            sysex_len = (sysex_len << 7) | (data[i] & 0x7F)
                            i += 1
                        i += sysex_len
                    else:
                        i += 1  # 普通 status byte
                else:
                    i += 1  # 合法数据字节
            pos = track_end
        else:
            pos += 1

    # 最简单有效的方式：直接用 clip=True 加上修补后的数据
    # 如果还是失败，最终回退到逐字节 & 0x7F
    try:
        return mido.MidiFile(file=io.BytesIO(bytes(data)), clip=True)
    except Exception:
        # 暴力修补：track 数据区所有 >127 的非 status 位置强制 & 0x7F
        # 重新扫描
        pos = 0
        patched = 0
        while pos < len(data) - 8:
            if data[pos:pos+4] == b'MTrk':
                track_len = struct.unpack('>I', data[pos+4:pos+8])[0]
                track_start = pos + 8
                track_end = min(track_start + track_len, len(data))
                running_status = 0
                i = track_start
                while i < track_end:
                    # 跳过 delta time (变长数量)
                    while i < track_end and data[i] & 0x80:
                        i += 1
                    if i < track_end:
                        i += 1  # delta time 最后一个字节

                    if i >= track_end:
                        break

                    byte = data[i]
                    if byte >= 0x80:
                        running_status = byte
                        i += 1
                    # 数据字节按 running_status 处理
                    if running_status == 0xFF:
                        # meta — 跳过
                        if i < track_end:
                            i += 1  # type
                        ml = 0
                        while i < track_end and data[i] & 0x80:
                            ml = (ml << 7) | (data[i] & 0x7F)
                            i += 1
                        if i < track_end:
                            ml = (ml << 7) | (data[i] & 0x7F)
                            i += 1
                        i += ml
                    elif running_status in (0xF0, 0xF7):
                        sl = 0
                        while i < track_end and data[i] & 0x80:
                            sl = (sl << 7) | (data[i] & 0x7F)
                            i += 1
                        if i < track_end:
                            sl = (sl << 7) | (data[i] & 0x7F)
                            i += 1
                        i += sl
                    elif running_status & 0xF0 in (0xC0, 0xD0):
                        # 1 data byte
                        if i < track_end and data[i] > 127:
                            data[i] = data[i] & 0x7F
                            patched += 1
                        i += 1
                    else:
                        # 2 data bytes
                        for _ in range(2):
                            if i < track_end and data[i] > 127:
                                data[i] = data[i] & 0x7F
                                patched += 1
                            i += 1
                pos = track_end
            else:
                pos += 1

        if patched:
            print(f"  [容错] 修补了 {patched} 个非法数据字节")
        return mido.MidiFile(file=io.BytesIO(bytes(data)), clip=True)


def parse_midi(midi_path):
    """解析 MIDI 文件，按音轨提取音符事件。

    返回: [(track_name, [(start_sec, duration_sec, midi_note, velocity), ...]), ...]
    忽略通道 10（打击乐通道，从 0 开始计数为通道 9）。
    """
    # clip=True: 将超出 0-127 范围的数据字节裁剪到合法区间，
    # 避免部分非标准 MIDI 文件导致 "data byte must be in range 0..127" 错误
    try:
        mid = mido.MidiFile(midi_path, clip=True)
    except Exception as e:
        print(f"  [警告] 标准方式加载失败 ({e})，尝试逐字节容错解析...")
        mid = _load_midi_fallback(midi_path)

    ticks_per_beat = mid.ticks_per_beat
    tempo_changes = collect_tempo_changes(mid)

    tracks_notes = []

    for track_idx, track in enumerate(mid.tracks):
        notes = []
        note_starts = {}   # (channel, note) -> (start_tick, velocity)
        current_tick = 0

        for msg in track:
            current_tick += msg.time

            if not msg.is_meta and hasattr(msg, 'channel') and msg.channel == 9:
                continue  # 跳过打击乐通道

            if msg.type == 'note_on' and msg.velocity > 0:
                key = (msg.channel if hasattr(msg, 'channel') else 0, msg.note)
                note_starts[key] = (current_tick, msg.velocity)

            elif msg.type == 'note_off' or (msg.type == 'note_on' and msg.velocity == 0):
                key = (msg.channel if hasattr(msg, 'channel') else 0, msg.note)
                if key in note_starts:
                    start_tick, velocity = note_starts.pop(key)
                    start_sec = ticks_to_seconds(start_tick, tempo_changes, ticks_per_beat)
                    end_sec = ticks_to_seconds(current_tick, tempo_changes, ticks_per_beat)
                    duration_sec = end_sec - start_sec
                    if duration_sec > 0.001:  # 忽略极短音符
                        notes.append((start_sec, duration_sec, msg.note, velocity))

        if notes:
            raw_name = track.name.strip() if track.name and track.name.strip() else ""
            # 只保留 ASCII 可读字符 + CJK/日韩字符，过滤乱码
            clean_name = ''.join(
                c for c in raw_name
                if (c.isascii() and c.isprintable())
                   or '\u4e00' <= c <= '\u9fff'    # CJK
                   or '\u3040' <= c <= '\u30ff'    # 日文
                   or '\uac00' <= c <= '\ud7af'    # 韩文
            ).strip()
            track_name = clean_name or f"Track_{track_idx}"
            tracks_notes.append((track_name, notes))
            print(f"  音轨 {track_idx} [{track_name}]: {len(notes)} 个音符")

    return tracks_notes


# ============================================================
# 音频渲染
# ============================================================

def pitch_shift_resample(audio, ratio):
    """通过重采样实现变调（同时改变播放速度）。

    ratio > 1: 音高升高，时长缩短（加速播放）
    ratio < 1: 音高降低，时长延长（减速播放）

    这正是"变调 + 倍速"的实现方式。
    """
    if abs(ratio - 1.0) < 1e-6:
        return audio.copy()

    original_len = len(audio)
    new_len = int(round(original_len / ratio))
    if new_len <= 0:
        return np.zeros(1, dtype=np.float32)

    # 线性插值重采样
    new_indices = np.linspace(0, original_len - 1, new_len)
    return np.interp(new_indices, np.arange(original_len), audio).astype(np.float32)


def render_track(notes, sample_audio, sr, base_midi_note):
    """渲染一个音轨的所有音符为音频数据。

    对每个音符:
    1. 计算与基准音高的半音差，得到变调比例
    2. 重采样实现变调
    3. 根据力度 (velocity) 调节音量
    4. 在 note-off 时添加淡出
    5. 叠加到输出缓冲区（支持复音）

    参数:
        notes: [(start_sec, duration_sec, midi_note, velocity), ...]
        sample_audio: MP3 样本的单声道音频数据
        sr: 采样率
        base_midi_note: 样本对应的 MIDI 音符编号

    返回: numpy float32 数组
    """
    if not notes:
        return np.zeros(sr, dtype=np.float32)

    # 计算需要的总时长
    max_end = max(start + dur for start, dur, _, _ in notes)
    sample_duration = len(sample_audio) / sr
    total_duration = max_end + sample_duration + 0.5  # 额外预留
    total_samples = int(total_duration * sr)

    output = np.zeros(total_samples, dtype=np.float64)

    attack_dur = 0.003    # 3ms 淡入防爆音
    release_dur = 0.05    # 50ms 淡出

    for start_sec, duration_sec, note, velocity in notes:
        # 1. 变调比例
        semitone_diff = note - base_midi_note
        ratio = 2.0 ** (semitone_diff / 12.0)

        # 2. 重采样变调
        shifted = pitch_shift_resample(sample_audio, ratio)

        # 3. 力度控制（使用平方曲线使音量感知更自然）
        vol = (velocity / 127.0) ** 2
        shifted = shifted * vol

        # 4. 音符时长处理
        note_samples = int(duration_sec * sr)
        release_samples = int(release_dur * sr)

        if len(shifted) > note_samples + release_samples:
            # 样本比音符时长长：在 note-off 处淡出
            fade_end = min(note_samples + release_samples, len(shifted))
            fade_len = fade_end - note_samples
            if fade_len > 0:
                shifted[note_samples:fade_end] *= np.linspace(1.0, 0.0, fade_len)
            shifted = shifted[:fade_end]

        # 5. 淡入（防止起始爆音）
        attack_samples = min(int(attack_dur * sr), len(shifted))
        if attack_samples > 1:
            shifted[:attack_samples] *= np.linspace(0.0, 1.0, attack_samples)

        # 6. 叠加到输出缓冲区
        start_sample = int(start_sec * sr)
        end_sample = start_sample + len(shifted)
        if end_sample > total_samples:
            shifted = shifted[:total_samples - start_sample]
            end_sample = total_samples
        if start_sample < total_samples and len(shifted) > 0:
            output[start_sample:start_sample + len(shifted)] += shifted

    # 防止削波：软限幅
    peak = np.max(np.abs(output))
    if peak > 0.95:
        output = output * 0.95 / peak

    return output.astype(np.float32)


def trim_silence(audio, sr, threshold=1e-5, tail_pad=0.5):
    """裁剪尾部静音，保留少量尾部空间。"""
    nonzero = np.nonzero(np.abs(audio) > threshold)[0]
    if len(nonzero) == 0:
        return audio[:sr]  # 至少保留 1 秒
    end_idx = min(nonzero[-1] + int(tail_pad * sr), len(audio))
    return audio[:end_idx]


# ============================================================
# 主程序
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description='MIDI to WAV 渲染器 — 用 MP3 音色播放 MIDI 文件',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python midi_to_wav.py song.mid piano_c4.mp3
  python midi_to_wav.py song.mid bell.mp3 -b 72 -o ./output
  python midi_to_wav.py song.mid sample.mp3 -sr 48000
        """
    )
    parser.add_argument('midi', help='输入的 MIDI 文件路径 (.mid/.midi)')
    parser.add_argument('sample', help='输入的 MP3 音频样本路径（0.5-2秒）')
    parser.add_argument('-o', '--output', default=None,
                        help='输出目录（默认与 MIDI 文件同目录）')
    parser.add_argument('-b', '--base-note', type=int, default=None,
                        help='手动指定样本基准 MIDI 音符编号（如 60=C4, 69=A4），'
                             '不指定则自动检测')
    parser.add_argument('-sr', '--sample-rate', type=int, default=44100,
                        help='输出采样率（默认 44100 Hz）')

    args = parser.parse_args()

    # --- 验证输入 ---
    if not os.path.isfile(args.midi):
        print(f"错误: MIDI 文件不存在: {args.midi}")
        sys.exit(1)
    if not os.path.isfile(args.sample):
        print(f"错误: MP3 样本文件不存在: {args.sample}")
        sys.exit(1)

    output_dir = args.output or os.path.dirname(os.path.abspath(args.midi))
    os.makedirs(output_dir, exist_ok=True)
    sr = args.sample_rate

    # --- Step 1: 加载 MP3 样本 ---
    print(f"\n[1/4] 加载音频样本: {args.sample}")
    sample_audio, _ = librosa.load(args.sample, sr=sr, mono=True)
    sample_dur = len(sample_audio) / sr
    print(f"  时长: {sample_dur:.2f}s | 采样率: {sr} Hz | "
          f"样本数: {len(sample_audio)}")

    # --- Step 2: 检测基准音高 ---
    print(f"\n[2/4] 检测基准音高...")
    if args.base_note is not None:
        base_midi = float(args.base_note)
        note_name = librosa.midi_to_note(int(round(base_midi)))
        print(f"  使用手动指定: {note_name} (MIDI {int(base_midi)})")
    else:
        base_midi = detect_pitch(sample_audio, sr)

    # --- Step 3: 解析 MIDI ---
    print(f"\n[3/4] 解析 MIDI: {args.midi}")
    tracks = parse_midi(args.midi)
    if not tracks:
        print("错误: MIDI 文件中没有可用的音符事件")
        sys.exit(1)

    total_notes = sum(len(notes) for _, notes in tracks)
    print(f"  共 {len(tracks)} 个有效音轨, {total_notes} 个音符")

    # --- Step 4: 渲染 & 导出 ---
    print(f"\n[4/4] 渲染音轨并导出 WAV...")
    midi_name = os.path.splitext(os.path.basename(args.midi))[0]
    exported = []

    for track_name, notes in tracks:
        safe_name = "".join(
            c if (c.isalnum() or c in ('_', '-', ' ')) else '_'
            for c in track_name
        ).strip().replace(' ', '_')

        out_path = os.path.join(output_dir, f"{midi_name}_{safe_name}.wav")

        print(f"\n  >> {track_name} ({len(notes)} 个音符)")
        audio = render_track(notes, sample_audio, sr, base_midi)
        audio = trim_silence(audio, sr)
        duration = len(audio) / sr

        sf.write(out_path, audio, sr)
        print(f"     -> {out_path}")
        print(f"     -> 时长: {duration:.1f}s")
        exported.append(out_path)

    print(f"\n{'='*50}")
    print(f"完成! 共导出 {len(exported)} 个 WAV 文件:")
    for f in exported:
        print(f"  {f}")

    return exported


if __name__ == '__main__':
    main()
