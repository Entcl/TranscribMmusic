# v1.1.1 补丁（固定目录 + 一键启动 + 乱码修复）

## 固定项目目录
本补丁按用户指定目录工作：
`D:\SOF\TranscribMmusic`

请把 ZIP 内文件解压到该目录，允许覆盖同名 `app.py` 和 `ensure_beat_this.py`。不要删除 `.venv`、outputs 或模型缓存。

## 一键启动
以后双击：
`一键启动.bat`

行为：
- 固定进入 D:\SOF\TranscribMmusic
- 如果 `.venv` 已存在，直接复用，不重建
- 只有缺少 Streamlit 时才用该环境安装 requirements
- 设置 Windows UTF-8 环境变量
- 设置 HF 镜像（已有 HF_ENDPOINT 时不覆盖）
- 启动 Streamlit

## 乱码修复
- beat_this 检查日志改成 ASCII 英文，避免 Windows 子进程代码页互相误解
- 子进程显式设置 PYTHONUTF8 / PYTHONIOENCODING
- Windows 启动器切换到 UTF-8 代码页

## 这次日志里的实际失败原因
日志显示：
`Error: MuseScore was not found. --format sheets ... requires MuseScore 4+`

这不是模型权重错误，也不是 CUDA 错误。程序此前勾选了五线谱 `sheets` 输出，但电脑未安装 MuseScore 4，因此 MuScriptor 退出码为 1。

v1.1.1 默认关闭“五线谱文件”选项，仍会执行转录并输出 MIDI。若要生成谱面，先安装 MuseScore 4，再勾选该选项：
https://musescore.org/en/download

如 MuseScore 安装在特殊路径，可设置系统环境变量 `MUSCRIPTOR_MUSESCORE`，值为 MuseScore4.exe 完整路径。

## PyCharm
项目解释器继续选择：
`D:\SOF\TranscribMmusic\.venv\Scripts\python.exe`

启动时不要用普通 Python Run 运行 app.py。应使用：
`D:\SOF\TranscribMmusic\.venv\Scripts\python.exe -m streamlit run app.py`

或者双击 `一键启动.bat`。

## 安全说明
本补丁不会删除或重建现有 `.venv`，不会删除模型缓存或历史 outputs。
