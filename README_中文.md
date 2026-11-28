# Music Transcriber v1.1（Windows 11）

本版本优先修复 v1 实测反馈中的安装、网络和 beat_this 权重下载问题；暂不扩展自动模型融合等新功能，以先保证第一版稳定运行。

## 本版改动

1. `install.ps1` 可通过 `powershell -ExecutionPolicy Bypass -File .\install.ps1` 启动，避免执行策略命令分属不同 PowerShell 会话。
2. `start.bat` 自动补充 WinGet Links 到 PATH，并默认使用 Hugging Face 镜像；如果你已设置 `HF_ENDPOINT`，会保留你的设置。
3. 新增 `ensure_beat_this.py`：检查 beat_this 权重是否为报告中的完整大小（81,058,141 bytes）及 ZIP 完整性；若缺失/损坏，使用 curl 断点续传并自动重试。不会把残缺文件交给 PyTorch 加载。
4. Streamlit 界面在推理前先检查 beat_this 权重，显示检查/下载状态；模型推理时持续显示日志和运行状态。
5. 默认 `medium`；对 6GB RTX 3060 Laptop 的 `large` 显示显存风险警告。
6. README 增加 PyCharm 解释器配置和启动说明。

## 一、安装（建议 Python 3.11 或 3.12）

报告中 Python 3.14.6 已经实测可运行，但部分音频/深度学习依赖的兼容性取决于 MuScriptor 与 PyTorch 版本。为减少环境变量，推荐 Python 3.11/3.12；如果你已有 Python 3.14 且现有 MuScriptor 能运行，可继续使用。

先安装：
- Python 3.11/3.12（或你已验证可用的 Python）
- NVIDIA 显卡驱动
- uv：`winget install --id=astral-sh.uv -e`

解压后在项目目录打开 PowerShell，**以下命令在同一个窗口执行**：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\install.ps1
```

如果 `uv` 刚安装而当前窗口找不到，关闭 PowerShell 再打开；脚本也会检查 WinGet Links 常见路径。

安装脚本会建立 `.venv` 并安装 Streamlit 等界面依赖，再检查 MuScriptor CLI 环境。

## 二、PyCharm 中解决 `ModuleNotFoundError: No module named 'streamlit'`

这通常不是代码错误，而是 PyCharm 正在使用另一个 Python 解释器；`streamlit` 安装在 A 环境，但 PyCharm 用 B 环境运行。

### 方法 A（推荐）

1. PyCharm 打开项目根目录 `D:\SOF\TranscribMmusic`（程序文件已统一放在该目录；不要再用旧的 `music_transcriber_v1_1` 子目录）。
2. `File → Settings → Project → Python Interpreter`。
3. 选择 `Add Interpreter → Add Local Interpreter → Existing`。
4. 选择项目目录下：
   `.venv\Scripts\python.exe`
5. 打开 PyCharm Terminal，执行：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

6. 不要用普通的 Python Run 按钮直接运行 `app.py`。Streamlit 项目应通过 Streamlit 启动器运行：

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

浏览器会打开本地网页界面。

### 方法 B（用 PyCharm Run Configuration）

- Run → Edit Configurations → `+` → Python
- Module name：`streamlit`
- Parameters：`run app.py`
- Working directory：项目根目录
- Python interpreter：项目 `.venv\Scripts\python.exe`

也可以双击 `start.bat` 启动。

### 快速诊断

在 PyCharm Terminal 执行：

```powershell
python -c "import sys; print(sys.executable)"
python -m pip show streamlit
```

第一条显示的 Python 路径应当是项目 `.venv\Scripts\python.exe`。如果不是，说明 PyCharm Terminal/项目解释器未选对。用同一个解释器安装：

```powershell
python -m pip install -r requirements.txt
```

## 三、模型授权与国内网络

MuScriptor 模型权重需先在 Hugging Face 对应模型页面接受许可。登录：

```powershell
uvx hf auth login
```

本程序默认设置 `HF_ENDPOINT=https://hf-mirror.com`，用于国内网络访问。若你自行设置了 `HF_ENDPOINT`，程序尊重已有值。`start.bat` 设置的环境变量会由 Streamlit 进程继承，并继续传给它启动的 `uvx` 子进程。

如不需要镜像，可在启动前设置：

```powershell
$env:HF_ENDPOINT="https://huggingface.co"
```

## 四、beat_this 权重完整性修复

MuScriptor 首次转录会用到 beat_this 权重，目标位置：

`%USERPROFILE%\.cache\torch\hub\checkpoints\beat_this-final0.ckpt`

本版本在转录前检查文件大小是否为 81,058,141 bytes，并检查其是否为完整 ZIP checkpoint。缺失或损坏时会调用 `curl.exe -L -C -` 续传，最多重试 40 轮；下载中断时保留部分文件，下次继续。若服务器不支持续传或文件校验失败，会给出错误，不会继续加载损坏权重。

需要 Windows 自带的 `curl.exe`（Windows 10/11 通常已提供）。如果系统没有 curl，请安装新版 Windows 或单独安装 curl。

## 五、运行建议（RTX 3060 Laptop 6GB）

- 默认选择 `medium`，实测反馈显示 RTX 3060 Laptop 6GB 可运行 medium。
- `large` 很可能显存不足；除非确认显存足够，否则不要选择。
- 首次先用 30～60 秒片段测试；确认成功后再处理 5～10 分钟完整曲目。
- 首次模型权重下载可能较久；界面会显示当前阶段和日志。下载缓存后，后续速度通常明显提升。

## 六、当前功能边界

本版保留 v1 的主要功能：音频导入、MuScriptor 转录、MIDI/MusicXML 文件输出、第二份 MIDI 导入比较。

**本版暂不做 small/medium 自动音符融合。** 实测报告显示两模型音符匹配率约 95%，但仍有低音和弦漏音、持续音切分差异、超长音误合并。简单投票或直接拼接会产生重复音符，因此应等下一阶段实现按音高、起音、时值、声部的对齐融合，并用真实标注音频验证后再启用。

## 官方项目

- MuScriptor：https://github.com/muscriptor/muscriptor
- Hugging Face：https://huggingface.co/organizations/muscriptor
