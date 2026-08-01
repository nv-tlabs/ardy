# M-3｜ARDY 本地推理与 TDD 操作记录

> **架构事实源：** [M-3｜ARDY Architecture & Verification Root](ardy-architecture.html)。
> 本文件是 M-3 的本地推理实验与操作记录，不再承担 ARDY 的总体架构语义；模块职责、事实源、数据流、测试层级、版本边界和变更路由以架构 HTML 为准。
>
> 本文记录 ARDY 在本机作为未来游戏动作资源生成器的最小可用开发边界。
> 本轮是本地 Modify，不创建 PR、不写入 GitHub、不推送远端。

## 1. 当前边界

- **物理仓库**：`local-motion/ardy`。
- **本地分支**：`codex/ardy-local-tdd`。
- **本轮基线 head**：`19dc2dd`（当前工作仍在本地 dirty tree，未推送）。
- **父目录关系**：父目录 `local-motion/` 被 VSCode-Dir 忽略；`ardy/` 自身是独立的嵌套 Git 仓库，因此 ARDY 的版本边界以这个嵌套仓库为准。
- **交付目标**：在浏览器 viewer 中输入 prompt、调整生成参数、生成一段 ARDY motion，并把生成会话保存到本地历史，供下一次重新加载。

这不是训练任务，也不是把 ARDY 改造成完整的 Godot/Blender 资产管线。当前先保护“能生成、能观察、能复现、能回看”的最短路径。

## 2. 版本管理边界

纳入本地 Git 的内容：

- ARDY 源码改动；
- 本地生成服务与 viewer UI；
- `tests/` 中的行为契约测试；
- 本文档及后续与本地推理直接相关的说明。

明确不纳入 Git：

- `.venv/`、Hugging Face cache、模型权重和下载中的临时文件；
- `local-motion/outputs/` 下的 `.npz`、`session.json`、`history.json` 和 MP4；
- 运行时日志、编译缓存、浏览器临时状态；
- 未经单独授权的远端 branch、PR、Issue 或 GitHub comment。

因此，“版本管理”在本轮表示可审计的本地分支和本地提交，不表示同步到云端。

大文件不进入 ARDY Git，也不使用 Git LFS。`docs/large-files.json` 只登记外部 HF cache 中 8 个完整 artifact 的字节数与 SHA-256；`scripts/harness.py --verify-large-files --require-large-files` 才会重新读取并强制核对这些文件。

## 3. 推理契约

### 3.1 设备分工

默认采用：

- **文本编码器**：CPU；
- **ARDY motion model**：有 CUDA 时使用 CUDA，否则使用 CPU。

文本编码器的设备由 `TEXT_ENCODER_DEVICE` 显式覆盖，例如：

```powershell
$env:TEXT_ENCODER_DEVICE = "cpu"
```

`TEXT_ENCODER_MODE=local` 选择本地 LLM2Vec 路径；它与设备选择是两个维度，不能因为选择 local 就把 8B 文本编码器隐式搬到 GPU。

### 3.2 生成阶段

viewer 的 `Generate` 操作必须能报告真实阶段，而不是只显示一个笼统的“生成中”：

1. 加载官方 LLM2Vec，并显示实际文本编码器设备；
2. 加载 ARDY Core，并显示实际 motion model 设备；
3. 报告模型 ready；
4. 准备帧数与 FPS；
5. 执行 diffusion，并显示 steps 与 CFG；
6. 解码关节位置；
7. 执行适用的 foot-contact 后处理；
8. 报告完成，或报告失败异常。

状态文本中的设备必须来自实际运行时配置，不能硬编码成 GPU。这样 CPU 文本编码器模式即使较慢，也能区分“正在加载”与“推理阶段卡住”。

### 3.3 参数与历史

当前 UI 暴露的最小参数是：

- prompt；
- duration；
- diffusion steps；
- CFG；
- seed；
- loop、播放速度和前方跟随镜头。

一次成功生成会在父目录的忽略区写入一个独立 session：

```text
local-motion/outputs/ardy_history/<session-id>/motion.npz
local-motion/outputs/ardy_history/<session-id>/session.json
local-motion/outputs/ardy_history/history.json
```

`history.json` 只保留仍然存在的 `.npz` 记录；选择历史项时重新加载该 motion，而不是重新调用模型。这样历史回看不会消耗一次新的推理，也不会依赖模型当时是否已经加载。

viewer 的 skinning 展示路径不继承模型的全局默认 dtype：当模型把默认 dtype 设为 bfloat16 时，`ardy/viz/core_skin.py` 会把 pose 归一到 rig 的 float32 计算 dtype，避免 `BFloat16 × Float` 在播放循环中退出进程。Windows 无 symlink 权限时，loader 会在实际 HF snapshot 调用前切到 copy-based cache 模式。

## 4. TDD 契约与验证

当前测试文件是 `tests/test_local_ardy_contract.py`，用 Python 标准库 `unittest` 编写，原因是本地虚拟环境当前没有安装 pytest；测试仍然直接保护行为边界，而不是测试实现细节。

目前已保护的契约：

1. 显式 CPU 文本编码器设备优先于 motion model 设备；
2. 生成服务默认把文本编码器放在 CPU，并报告实际 ARDY model 设备；
3. 生成历史包含 motion、参数清单，并可以从 manifest 重新加载；
4. viewer skinning 接受 bfloat16 pose，并使用 float32 rig 计算；
5. Windows HF cache 禁用 symlink snapshot 模式；
6. Harness 拒绝 LFS、验证大文件字节数/SHA、区分快速 warning 与显式完整校验；
7. architecture HTML 仍由结构契约与 Rust reader 读取通过。

在 ARDY 仓库根目录执行：

```powershell
& "..\.venv\Scripts\python.exe" -m unittest discover -s tests -p "test_*.py" -v
& "..\.venv\Scripts\python.exe" -m compileall ardy scripts tests
& "..\.venv\Scripts\python.exe" scripts\harness.py --require-large-files --viewer-url "http://localhost:2334/"
```

快速 Harness 不重复读取全量权重；需要核对 8 个大文件时追加 `--verify-large-files`。完成条件是：测试通过、源码可编译、Git diff 可审阅，并且没有把模型缓存或生成产物加入 staged files。真实模型 smoke 必须单独记录，不可由 mock contract 或 HTTP 200 代替。

## 5. 启动本地 viewer

在 ARDY 仓库根目录：

```powershell
$env:TEXT_ENCODER_MODE = "local"
$env:TEXT_ENCODER_DEVICE = "cpu"
& "..\.venv\Scripts\python.exe" scripts\visualize.py <已有的-motion.npz>
```

viewer 的生成历史保存在 `local-motion/outputs/ardy_history/`，该目录故意不进入 ARDY Git。首轮加载 8B 文本编码器可能需要较长时间；之后由本地进程复用已加载的生成服务，避免每次点击 Generate 都重新加载编码器。
在 Windows 普通账户下，loader 会避免 Hugging Face snapshot symlink；这可能增加一次本地 copy 的磁盘占用，但不要求管理员权限，也不把权重复制进 Git。

## 6. 当前拒绝或延后的范围

本轮不做以下事项：

- 训练、微调或重新制作 LLM2Vec/ARDY 权重；
- 把远端模型下载、HF 登录或云端服务写入版本控制；
- 立即实现 FBX/glTF 导出、Godot skeleton retarget 和标准动画资产打包；
- 引入新的中央状态机、治理 schema 或独立服务框架；
- 为了让检查器变绿而扩大测试/CI 范围；
- 把 parent `local-motion` 下的临时渲染脚本和模型缓存强行移动进 ARDY 仓库。

这些方向可能有长期价值，但它们不是当前“生成一段可观察 motion 并保留可复现历史”的必要条件。下一轮只有在实际生成结果暴露具体失败样本后，才根据失败样本增加测试或修复。

## 7. 下一停止条件

本轮 Harness/框架切片在以下条件全部满足后停止：

- 11 个本地 unittest 契约通过（其中 5 个本地推理、5 个 Harness、1 个 architecture）；
- `ardy`、`scripts`、`tests` 可以通过编译检查；
- 8 个已登记大文件的字节数与 SHA-256 已完成一次显式核对；
- 文档已记录设备、历史和 Git 边界；
- 本地提交完成但没有 push；
- 最终报告明确区分已验证事实、真实 smoke 的失败/未完成边界和拒绝项。
