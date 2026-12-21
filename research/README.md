# research — 研究脚本

这里放的是主程序（`app.py`）不会用到的实验代码，按阶段分三层。每个脚本都是
一次性的分析工具，互相之间没有依赖，只共同依赖：

- 项目根目录的 `render_wav.py`（加法合成渲染器）
- `data/` 目录里的音频缓存与 MIDI / WAV 素材（整个目录不入库）

## 目录

| 子目录 | 阶段 | 内容 |
|---|---|---|
| `v3_rhythm/` | v3 节奏修正 | 用起音包络与 MIDI 网格互相关，找出记谱偏早的段落并整体后移 |
| `v4_melody/` | v4 旋律重识别 | 按固定槽位逐格读谱，用色度与谐波显著性判断实际音高 |
| `v7_hybrid/` | v5→v7 混合版 | 逐音在 v3b / v5 之间仲裁，构建最终混合版并验证 |

`v7_hybrid/` 里的 `*.json` 是各步的中间产物（`slots2.json`、`pair.json`、
`match.json`、`final_pitch2.json` 等），脚本会就地读写，所以它们和脚本放在
一起。

## 路径约定

每个脚本顶部都有一段统一的路径推导，不再有硬编码的绝对路径：

```python
_HERE = _os.path.dirname(_os.path.abspath(__file__))   # research/<stage>/
_PROJ = _os.path.dirname(_os.path.dirname(_HERE))      # 项目根目录
_DATA = _os.path.join(_PROJ, "data")                   # 所有素材与缓存
```

`data/` 是脚本读写素材的唯一位置：输入 MIDI / WAV、`song48k.f32` 音频缓存、
以及生成的 v3b / v5 / v7 MIDI 都在这里。目录里没有任何子文件夹。

需要导入 `render_wav` 或同级模块的脚本，会用
`sys.path.insert(0, _PROJ)` / `sys.path.insert(0, _HERE)` 把目录加进去。
因此整个项目文件夹可以随意移动或改名，代码不用改。

## 运行

```bash
# 例：重跑 v3 的节奏修正（只报告，不写文件）
python research/v3_rhythm/rhythm_v3_final.py --dry-run

# 例：重建 v7 混合版
python research/v7_hybrid/build_v7.py
```

## 注意

- `data/` 里的素材不在仓库里。缺少时，涉及 MIDI 或音频的脚本会报“找不到文件”，
  这是预期行为，需要先把素材放回去。
- 这些脚本没有测试，也没有统一入口；它们是探索过程中的记录，保留是为了让
  `docs/` 里的结论可以被复现。
