# Music · Recital Pearl 88

一架可由程序演奏的三踏板钢琴，五次肖邦《第一叙事曲》演奏，以及从读谱到复听的笔记。

**[听初版《回信》](https://github.com/SherimaX/Music/releases/download/pearl-88-20261219/Chopin-Ballade-1-Letters.flac)**　·　[五版对听与小节定位](PerformanceMemory/READINGS.md)　·　[去寻找美](PerformanceMemory/ART.md)　·　[下载琴与全部无损录音](https://github.com/SherimaX/Music/releases/tag/pearl-88-20261219)

> 旋律唱到 G，低音 G 过一拍就来了。等同一句话再回来的时候，低音还会回答吗？

从这个问题出发，试着听第 9、95、195 和 208 小节。每一版各有 5,021 次击弦，记录了什么时候入键、旋律如何走、什么时候松开和三条踏板轨迹。可以直接听原来的 FLAC，也可以拿一份演奏文件改写自己的回答。

## 从哪里开始

| 想做的事 | 入口 |
| --- | --- |
| 听五版，比较同一个乐句 | [《回信》到《满座》](PerformanceMemory/READINGS.md) |
| 看演奏选择是怎样形成的 | [给下一位坐到琴前的人](PerformanceMemory/NEXT.md) · [会、好、精、绝](PerformanceMemory/MUSICIANSHIP.md) |
| 研究作品与风格 | [读谱和声部](PerformanceMemory/THEORY.md) · [作曲家的口气](PerformanceMemory/STYLE.md) · [五位钢琴家的分句](PerformanceMemory/BALLADE.md) |
| 写一份演奏 | [演奏文件格式](Recital/Pianist/Resonance/PLAY_SCORE.md) · [初版示例](examples/ballade-I.json) |
| 从力、方向、角度和落点开始 | [单次施力](Recital/Pianist/Resonance/KEY_PRESS.md) · [连续接触和直接激弦](Recital/Pianist/Resonance/CONTACTS.md) |
| 改进声音和计算效率 | [钢琴模型](Recital/Pianist/Resonance/PEARL.md) · [声压与麦克风计算](Recital/Pianist/Resonance/FastPearl/README.md) |

## 让这架琴出声

Windows x64 实测环境为 Python 3.13、支持 AVX2 的 CPU、Visual Studio C++ 桌面开发工具，以及带有 oneMKL 运行库的 Python 环境。音频由 CPU 计算。初次运行会在本地编译，短练习也可能需要几分钟。仅听发行页的 FLAC 无需安装。

从全新目录开始，在 PowerShell 运行。已有环境可跳过建环境的两行。使用 Conda 时，要在当前环境的 `Library\bin` 下能找到 `mkl_rt.2.dll` 或 `mkl_rt.dll`。若使用独立的单精度 FFTW 运行库，可将 `PEARL_FFTW` 设为库的完整路径。

```powershell
git clone https://github.com/SherimaX/Music.git
Set-Location Music
conda create -n pearl88 python=3.13 pip mkl
conda activate pearl88
python -m pip install -r requirements.txt
python get_instrument.py
```

模型约 302 MB，安装脚本会检查大小和 SHA-256。已从[发行页](https://github.com/SherimaX/Music/releases/tag/pearl-88-20261219)下载的文件可用 `python get_instrument.py --from-file "路径/Pearl88.piano.npz"` 安装。模型和录音成品独立存放在发行页，代码仓库保留运行时需要的声学数据。

**先弹四秒。** 两个和弦来自肖邦第一叙事曲第 106、107 小节。八次触键各有不同的施力、方位、角度和落点。

```powershell
$r = 'Recital/Pianist/Resonance'
python -B -X utf8 "$r/score_take.py" check examples/two-chords.json
python -B -u -X utf8 "$r/score_take.py" play examples/two-chords.json output/Chords-01
```

完成后打开 `output/Chords-01/Release`。WAV 和 FLAC 均为 48 kHz、24 位立体声，另有 MP3。每次演奏用新的目录名。`check` 只计算动作，安装 Python 依赖后就可运行。

**再弹一整首。** 更换演奏文件即可。第一套命令用到的变量 `$r` 仍指向同一个目录。

```powershell
python -B -u -X utf8 "$r/score_take.py" play examples/ballade-I.json output/Letters-I-01
```

演奏谱与连续施力共用一条并行音频路径。`PEARL_TEAM` 控制计算线程数，默认 4。`PEARL_MODEL` 可指定模型路径。默认把录音写入仓库内的 `output`，换盘时设置 `PEARL_OUTPUT`，并把命令行中的演奏目录也指向该目录下的新文件夹。`PEARL_CACHE` 可选，用于指定该目录内可复用的本机编译缓存。

## 核对存档

```powershell
python -B -X utf8 verify_archive.py
python -B -X utf8 get_instrument.py --check
python -B -X utf8 -m unittest discover -s Recital/Pianist/Resonance -p "*_test.py"
python -B -X utf8 Recital/Pianist/Resonance/FastPearl/pipeline_test.py
```

第一条命令从六份演奏文件重算控制数据。若六个发行附件也在同一目录下，可用 `python -B -X utf8 verify_archive.py --assets 路径` 一起核对。[存档清单](archive.json)记录文件摘要、控制数据摘要及四秒练习的浮点母带参考值。不同 CPU、数学库或引擎版本可能产生末位差异。五份原版 FLAC 保存了当时的声音。

本仓库聚焦钢琴音频和音乐理解。包含实际运行所需的声学结构、房间响应和编译源码。完整外观、视频工程、现场工作目录、外部演奏录音与原始采样库均留在存档范围之外。

[谱本、校准数据和署名](CREDITS.md)

---

**English** · A CPU-based, three-pedal piano with 88 keys, 243 strings and a single rendering pipeline for authored scores and continuous physical contacts. The [release](https://github.com/SherimaX/Music/releases/tag/pearl-88-20261219) contains the numerical instrument and five independent recordings of Chopin’s Ballade No. 1. Run the commands above from the repository root. See [controller input](Recital/Pianist/Resonance/CONTACTS.md) and [model notes](Recital/Pianist/Resonance/PEARL.md).
