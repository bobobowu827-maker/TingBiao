# 开发与测试

[返回首页](../README.md) · [使用指南](guide.md)

## 代码地图

| 目录或文件 | 主要职责 |
| --- | --- |
| [chrome-extension/](../chrome-extension/) | Manifest V3 扩展。点击动作、单页采集、后台处理、配对和状态显示。 |
| [tingbiao/static/](../tingbiao/static/) | 工作台、网页分享、回听时间轴、通知记录与配对引导页。 |
| [server.py](../tingbiao/server.py) · [extension_bridge.py](../tingbiao/extension_bridge.py) | 回环 HTTP 和 WebSocket 服务、扩展绑定和消息校验。 |
| [bilibili.py](../tingbiao/bilibili.py) · [session_manager.py](../tingbiao/session_manager.py) | 房间解析、来源管理、音频输入与会话生命周期。 |
| [asr_engine.py](../tingbiao/asr_engine.py) · [keywords.py](../tingbiao/keywords.py) | 流式识别、分段、跨段匹配与时间定位。 |
| [db.py](../tingbiao/db.py) · [exporter.py](../tingbiao/exporter.py) | SQLite 持久化、录音索引、带标记 WAV、字幕与文本导出。 |
| [feishu.py](../tingbiao/feishu.py) | 可点击的直播间标题、签名、冷却与投递状态。 |
| [scripts/](../scripts/) · [tests/](../tests/) | 安装、启停、合成语音、回归测试与独立验证。 |

音频从公开直播流、工作台单页分享或 Chrome 扩展进入同一个本机服务。服务生成单声道 WAV 和带时间的识别分段。文字定稿后，匹配器把命中写入本机数据库，通知模块对需要提醒的词单独判断冷却和投递。没有配置机器人也能转写、定位和导出。

## 复现测试

在 Apple Silicon Mac 的项目根目录操作。需要 `uv`、`ffmpeg`（含 `ffprobe`）、桌面版 Google Chrome 和 macOS 的普通话语音 Tingting。可用 `say -v '?'` 检查语音列表。安装 Node.js 可以覆盖扩展 JavaScript 的签名向量测试。

```bash
./scripts/install.sh
export NO_PROXY=127.0.0.1,localhost
export no_proxy=127.0.0.1,localhost
.venv/bin/python scripts/prepare_test_audio.py
.venv/bin/python -m pytest -q --tb=short
```

- 安装脚本使用 [uv.lock](../uv.lock) 中的版本和 Python 3.12，包含开发依赖。首次运行需要下载依赖与识别模型。更换目录后请重新运行安装脚本。
- [prepare_test_audio.py](../scripts/prepare_test_audio.py) 调用本机语音合成，生成普通话短句、两路隔离样本、同词干扰音频和时间标注。文件写到 `test_artifacts/fixtures/`。无需真实录音、平台登录态或飞书群。
- 合成样本适合比较同一环境下的代码改动。音色或系统版本变化可能影响识别结果。不要用合成样本推算真人直播的识别准确率。

## 独立检查

以下命令都在生成样本后执行。建议在单独的测试副本中运行，避免与正在进行的收听相互影响。

### 从语音到标记和通知

```bash
mkdir -p test_artifacts/reports
.venv/bin/python scripts/verify_delivery.py \
  test_artifacts/fixtures/tingting_fixture.wav \
  --out test_artifacts/reports/delivery.json
```

脚本启动隔离的服务和本机模拟机器人，以正常语速送入音频，核对签名、冷却、导出 WAV 的标记数和记录清理结果。请同时检查报告中的缺陷列表与接收计数。

### 扩展双标签页隔离

安装适用于 Apple Silicon 的 Chrome for Testing。若本机路径与脚本默认值不同，用 `--chrome-path` 指定该测试浏览器的**可执行文件**，不要使用日常 Chrome 的个人资料目录。

```bash
.venv/bin/python scripts/verify_production_extension.py \
  --normal-background --closed-sec 22 \
  --chrome-path "/path/to/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"
```

脚本用临时配置加载本仓库的扩展，收听 A、前台播放 B、关闭控制页面后再恢复。检查录音是否保留 A，是否混入 B 的测试音或专属词，以及导出标记和模拟通知是否一致。测试浏览器使用无声输出，扬声器实际表现需要另行检查。

## 提交问题和改动

反馈时，建议写明 macOS、Chrome 和扩展版本，选用的收听方式、最短复现步骤、预期与实际结果。能用合成语音复现时，优先提供生成命令。

提交前用 `git diff --cached --stat` 和 `git diff --cached` 检查暂存内容。请勿上传真实录音、直播原话、完整日志、配对串、机器人凭据、浏览器资料或带有登录参数的链接。测试报告可能含有本机路径和临时标识，分享前请先脱敏。
