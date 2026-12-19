# 从手指给出的力到琴槌击弦

For changing forces, finger substitutions, partial returns, silent keys and direct wire impulses, see [physical contacts](CONTACTS.md). The fixed Press examples below keep their original behaviour.

[输入格式](PLAY_SCORE.md)　·　[触键计算](key_press.py)　·　[静默测试](key_press_test.py)　·　[离线演示](key_press_lab.py)

## 先想好要听到什么

和弦里的几个声部可以先后开口，也可以一起发声。先决定哪一个声音要被人听见、它往哪里去。给定施力后，有两个问题可以分开问。所有指头同时开始动，声音会怎样排列？想让各声部一起到弦，哪一指该先开始？前者用 `contact_on`，后者用 `on`，单位均为秒。

## 一个可以复算的例子

以中央 C 为例。力度 2 N，横向落在键的中线，键在起点静止。角度从竖直向下量。以下是模型值。

| 距白键前缘 | 方位和倾角 | 起始驱动力矩 | 触键至击弦 | 击弦时槌速 |
|---|---|---|---|---|
| 25 mm | 垂直 | 522.0 N·mm | 56.49 ms | 1.456 m/s |
| 105 mm | 垂直 | 362.0 N·mm | 74.65 ms | 1.082 m/s |
| 25 mm | 朝琴里 20° | 463.0 N·mm | 61.47 ms | 1.336 m/s |
| 25 mm | 朝自己 20° | 518.1 N·mm | 56.86 ms | 1.442 m/s |

第一行的槌速若要在 105 mm 的落点竖直压出，力约为 2.88 N。这说明落点靠里虽可能有利于手形，却需要手指提供更多的力来获得同样的槌速。单键的杠杆计算不能决定整个手臂是否省力。演示页可先记下一次击弦，移动落点后点“保持原槌速”。反算只在明确要求时运行，演奏输入仍完全由给定的力驱动。合奏图里的提前量以同一和弦最后开始下压的一指为基准，耗时最长的一指最早开始。

## 运动怎样传给乐器

- 使用手模的 `pianist_hand.keybed` 几何。琴键外形取平坦的受力区，避开黑键圆肩与前唇。白键里段随左右黑键变窄。验证的是压力中心，指腹可以越过这个范围。
- 在随键转动的坐标内，向右、向里、向上依次为 x、y、z。用毫米表示从支点到压力中心的向量 `(x, −L, h)`。施力分解为 `(Fx, Ft, −Fn)`。可传递的切向合力最多为 `0.54 Fn`，上限沿用 `motor_keys.touch`。超限时报告 `limited`，结果仅供估计。
- 取叉积的 x 分量 `L Fn − h Ft` 驱动琴键。其余两项是导向结构承担的力矩。横向偏心可以改变它们。理想刚性单轴杠杆中，纯左右平移落点不会直接改变槌速。
- 令 `θ` 为琴键转角，`s` 为原击弦机构的等效行程。以 `τx dθ/ds` 传递力。按原三个踏板演奏入口的惯性、静阻、回弹和阻尼，从静止积分到 8.35 mm 脱进。脱进后按 4.93 的传动比和 1.95 mm 的自由飞行距离求到弦速度和时刻。键面不是按听到的速度倒画，实际计算出的行程直接进入制音器的支撑轨迹。
- 工具保留未动、半途停住、飞行不足与成功击弦四种结果。演奏入口拒绝无声、超出可控速度或前一音尚未完全复位的受力指令。原来的速度输入仍可使用原有的快速重复动作。踏板、离键、自由余响照旧。
- 假设施力向量固定、压力中心留在键面同一点。没有完整的肌肉、指骨、滑动或皮肤接触斑解算。摩擦上限、键惯性等是模型参数。尚未用实测逐指数据标定。角度不直接控制明暗，没有给前推或回带另贴音色。静默实验只验证运动和输入传递。

## 把一个音放回和弦

演示页可以同时载入两份短谱。`--exercise` 比较一起触键和一起击弦。`--excerpt` 另保留各声部在原句中的先后。两种输入都可用 `on` 或 `contact_on`，同一小节、同一拍位的各音视为一组，各键只列一次。每个和弦单独起算，横线共用毫秒比例。原句右侧数字以该组原来最早的一次击弦为零。

点一个音名，将这一音带到键盘上。改变落点或施力，另几声保持原样。在“按原句起手”模式里，这一指也保留原来的触键时刻，灰线为先前的击弦时刻。切换到“同时触键”可以看单由键程形成的时间差。切换到“同时击弦”可以看为了齐奏该提前多久。每次只试一音，重新选择音名时恢复谱中数据，任何修改都只在页内生效。

先弄清是由手指起动的时间决定乐句，还是要让乐句预想的时刻反过来决定手指的起动。给定的落点和角度可以有许多种，无法凭槌速还原曾经的手势。若按完整演奏的击弦摘出几个音独立试算，不能据此认为上下文中的重复触键也已验证。

## 复现

在工程根目录运行。前两条命令只算动作。最后一条会写一份独立的静默 HTML，里面有和弦、施力方位和落点控制。用浏览器打开它。每次输出用新文件名。

```powershell
python -B -X utf8 Recital/Pianist/Resonance/key_press_test.py
python -B -X utf8 Recital/Pianist/Resonance/score_take.py check examples/two-chords.json
python -B -X utf8 Recital/Pianist/Resonance/key_press_lab.py output/Touch.html --exercise examples/two-chords.json
```

```python
from Recital.Pianist.Resonance.key_press import Press, solve, match_speed
s = solve(60, Press(force_n=2, position_mm=(0, 25), direction_deg=0, angle_deg=20))
print(s.summary())
deeper, result = match_speed(60, Press(2, (0, 105), 0, 20), s.impact_m_s)
print(deeper.force_n, result.duration_s)
```
