# 从写好的演奏到 Pearl 88

写定一首演奏用本页的格式。若直接输入随时间移动的接触、力和角度，请读[连续触键](CONTACTS.md)。

[两个和弦](../../../examples/two-chords.json)可用来试音。[五份全曲文件](../../../PerformanceMemory/READINGS.md)保留了各自的演奏意图、音符和踏板。

从 Music 源码根目录运行 [score_take.py](score_take.py)。用编曲或读谱时保留的声部、拍子和表达选择，写一份 **Performance.json**。这份文件描述听见的时刻、发音和踏板。乐谱另存，保留调号、节奏拼写、连线、休止和表情。先想好音乐，琴只负责发声。

## 文件

下面只有两个测试键，用来说明格式。所有时间共用同一条秒表，单位为秒。注释和标题都可以用中文。文件本身用 UTF-8 严格 JSON。

```json
{
  "title": "键盘示例",
  "composer": "Recital",
  "intention": "中踏板接住低音，第二个键离开时仍听见第一个。",
  "seconds": 7.5,
  "bars": [0.6, 2.6],
  "notes": [
    {"bar": 1, "beat": 0, "hand": 1, "key": 48, "on": 0.6, "end": 1.18, "velocity": 55, "role": "bass"},
    {"bar": 2, "beat": 0, "hand": 0, "key": 60, "on": 2.6, "end": 2.99, "velocity": 49, "role": "singer"}
  ],
  "sostenuto": [[0.88, 3.52, [48]]]
}
```

- `title`、`intention`、`seconds`、`notes` 必填。`seconds` 包括第一音前的等待、释放和末尾完整的余响，按毫秒取整。引擎接受少于 40 分钟的一次演奏。`bars` 是按演奏先后排列的小节线时间，可省略。反复按实奏展开。
- 每次真正击弦写一行，包括装饰音。合并同键同一时刻的共享音头。延音线留一次击弦和一次最终放开。`bar` 标识小节，`beat` 是小节内的谱面位置，从 0 起，单位在全曲保持一致。它们和 `role` 供日后读谱。`hand` 为右 0、左 1。音轨无手部动画。
- `key` 为 MIDI 21 至 108。`on` 是琴槌到弦的目标时刻，`end` 是放开琴键的时刻。琴键下行要在 `on` 前开始。同键重复时引擎会给下一次下键留出回程，检查实际释放。`velocity` 取大于 0 到 127，控制槌速。可分开写 `touch`（入键速度比例，默认 0.76）、`gate`（回程控制，默认 0.55）、`shade`（音色层偏移，默认 0）。后两者与谱面时值分别记录。需要时加 `group`、`finger` 和 `ids`。
- 三踏板互相独立，省略的轨道保持松开。右踏板 `damper` 每次写 `[起, 止, 深度, 换踏保留量, 下踩用时, 抬起用时]`，最后四项默认 0.87、0、0.081、0.098。连续换踏时后一段紧接前段，保留量写在后一段。左踏板 `soft` 写 `[起, 止, 深度, 过渡用时]`，后两项默认 0.66、0.27。深度为 0 到 1。中踏板 `sostenuto` 写 `[起, 止, [要接住的 MIDI 键]]`。真正压住的键必须相符。捕捉时先松开右踏板，左脚从柔音移到中踏板需留时间。
- 默认 `seat` 为 `salon`，`action_db` 为 −15，与《回信》的听音位置一致。古典重奏、歌声或其他音源请先看对应乐器指南。无需套用这台钢琴的响度与空间。

## 从施力开始

可以把一颗音的 `velocity` 和 `touch` 换成下面的 `press`。保留其他音原有的输入。每颗音选一种时钟。写 `contact_on`，指头从这个时刻开始施力，击弦时刻由力学决定。写 `on`，琴槌必须在这个时刻到弦，系统倒推何时开始施力。两种写法的 `end` 都是松键时刻。

```json
{
  "bar": 1, "beat": 0, "hand": 0, "key": 60, "contact_on": 0.5, "end": 1.2,
  "press": {
    "force_n": 2.0, "position_mm": [0, 25],
    "direction_deg": 0, "angle_deg": 20
  }
}
```

落点是压力中心，横向以该键中心为零，向高音为正。纵向从白键前缘向琴里量，黑白键共用原点。`direction_deg` 是水平投影的方向，0° 朝琴里，90° 朝高音，180° 朝演奏者，−90° 朝低音。`angle_deg` 从垂直向下量到施力向量，取 0° 至 90°。垂直时方位不起作用。手指姿势和琴键转角另有含义。

[静默触键试验与计算约定](KEY_PRESS.md) 说明怎样比较同一处的不同角度、同一个和弦的不同起键时间，以及模型能说明什么。输入过轻时，独立试验会报告没响的原因。演奏谱要求真正击弦，遇到这种输入会指明音符并停下。

## 录一次，封装可以单独恢复

从仓库根目录运行。先[装好模型和依赖](../../../README.md)，再选一个全新的演奏目录。以下命令用 PowerShell。

```powershell
$player = 'Recital/Pianist/Resonance/score_take.py'
$inputPlan = 'examples/two-chords.json'
$takeFolder = 'output/Study-01'
python -B -X utf8 $player check $inputPlan
if ($LASTEXITCODE -ne 0) { throw 'Review the action before playing' }
python -B -u -X utf8 $player play $inputPlan $takeFolder
```

`check` 计算触键和踏板，不生成声音。`play` 会记录演奏数据与校验值，用同一架 [Pearl 88](PEARL.md) 演奏。[并行计算](FastPearl/README.md)已内置，无需选择模式。默认录音位置为 `salon`。更换听音位置前请查阅 [listeningroom.py](listeningroom.py)。

`Room.wav` 是未调电平的浮点母带，峰值可能高于 0 dBFS。播放和分享请用 `Release`。整曲使用一次固定增益和三角分布抖动，输出 48 kHz 立体声 24 位 WAV、采样相同的 FLAC 和 320 kbps MP3。导出时检查帧数、无损采样和真峰值。

若 `Room.wav` 和 `Field.json` 已经写好，只有成品封装失败，可直接从母带导出。目标必须是本次录音内的新目录名。

```powershell
python -B -X utf8 $player export $takeFolder Release-02
```

保留 `Performance.json`、`Before.json`、`Field.json`、`Piano.keys.npz`、母带和成品。`Work/Pearl88` 储存临时编译文件。可用环境变量 `PEARL_CACHE` 指定输出目录里的可信缓存子目录，让多次演奏共享已编译的代码。只使用自己本地生成的缓存。
