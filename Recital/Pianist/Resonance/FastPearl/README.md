# Pearl 音频计算

演奏谱和直接触键都由 [Studio](../pearl_studio.py) 发声。它复用琴的静态数据，在物理求解结束的区块上收取麦克风信号，并行计算声压，再按弦组次序合并。两种输入共用这一条路径。

从仓库根目录运行。第一条测试单独检查缓存、混音和声压计算。第二条在相同输入上预热后记录三次渲染时间、声音摘要和各部分耗时。

```powershell
$r = 'Recital/Pianist/Resonance/FastPearl'
$env:NUMBA_CACHE_DIR = "$PWD/output/numba"
python -B -X utf8 "$r/pipeline_test.py"
python -B -u -X utf8 "$r/profile_studio.py" output/profile-01 output/cache
```

保持同一台机器、线程数、输入和采样率再比较耗时。冷启动包含编译时间。判断音色时用同一个增益，听完整句和它的余音。
