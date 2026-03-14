# MIDI to WAV —— 用自定义音色渲染 MIDI

将一段短音频（MP3/WAV，0.5–2 秒）作为"乐器音色"，驱动 MIDI 文件中的每个音符发声，最终导出 WAV 音频。

核心思路很简单：对于 MIDI 里的每个音符，计算它与音频样本基准音高的半音差，然后通过重采样（变速 = 变调）让样本以正确的音高播放，再按力度调节音量、叠加所有同时发声的音符，就得到了最终的音频。

## 快速开始

```bash
pip install -r requirements.txt
python midi_to_wav.py song.mid sample.mp3
```

输出的 WAV 文件默认保存在 MIDI 文件所在目录，每个音轨单独一个文件，命名格式为 `{midi名}_{音轨名}.wav`。

## 命令行参数

```
python midi_to_wav.py <midi文件> <音频样本> [选项]
```

| 参数 | 说明 |
|------|------|
| `midi` | MIDI 文件路径（.mid / .midi） |
| `sample` | 音频样本路径（MP3、WAV 等 librosa 支持的格式） |
| `-o, --output` | 输出目录，默认与 MIDI 文件同目录 |
| `-b, --base-note` | 手动指定样本的基准 MIDI 音符编号（如 60 = C4），不指定则自动检测 |
| `-sr, --sample-rate` | 输出采样率，默认 44100 Hz |

## 使用示例

```bash
# 最简用法：自动检测样本音高
python midi_to_wav.py song.mid piano_c4.mp3

# 手动指定样本是 C5（MIDI 72），输出到 ./output 目录
python midi_to_wav.py song.mid bell.mp3 -b 72 -o ./output

# 以 48kHz 采样率导出
python midi_to_wav.py song.mid sample.mp3 -sr 48000
```

## 工作原理

整个渲染过程分四步：

**1. 加载音频样本** — 用 librosa 读取 MP3/WAV，转为单声道、统一采样率。

**2. 检测基准音高** — 用 pyin 算法分析样本的基频，取有效帧的中位数作为基准 MIDI 音符编号。也可以用 `-b` 参数跳过检测直接指定。

**3. 解析 MIDI** — 用 mido 读取 MIDI 文件，提取每个音轨中的音符事件（起始时间、持续时长、音高、力度），正确处理中途的 tempo 变化。自动跳过通道 10（打击乐）。

**4. 渲染音频** — 对每个音符：

- 算出目标音高与基准的半音差 `d`，得到变调比例 `r = 2^(d/12)`
- 对样本做线性插值重采样，长度变为原来的 `1/r`——这相当于以 `r` 倍速播放，音高自然升高/降低了 `d` 个半音
- 按 MIDI velocity 用平方曲线映射音量（更接近人耳感知）
- 加 3ms 淡入、50ms 淡出防止爆音
- 叠加到输出缓冲区（天然支持复音/和弦）
- 最后做软限幅（peak normalize 到 0.95）防止削波

## 依赖

```
mido        — MIDI 文件解析
librosa     — 音频加载与音高检测
soundfile   — WAV 文件写入
numpy       — 数值计算
```

## 适合做什么

- 用一个钢琴单音样本快速试听 MIDI 编曲效果
- 用人声、铃声、合成器音色等非常规声音"演奏" MIDI
- 批量把 MIDI 转成带特定音色的音频素材
- 学习 MIDI 解析和音频 DSP 的入门项目

## 局限性

- 变调通过重采样实现，音高偏离基准越远，音色变化越明显（升高会变"花栗鼠"，降低会变"慢放"）
- 不含混响、滤波等后处理效果
- 不处理 MIDI 通道 10 的打击乐事件
- 不支持 MIDI Control Change（如踏板、弯音轮等）
