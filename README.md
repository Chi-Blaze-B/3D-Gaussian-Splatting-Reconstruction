<h1 align="center"><strong>3D Gaussian Splatting Reconstruction</strong></h1>
<p align="center">
  <!-- 项目标题 -->
  <img src="https://img.shields.io/badge/🌟_3D_Gaussian_Splatting-Reconstruction-FF6F00?style=flat-square&logo=github&logoColor=white" alt="Project">
  <br><br>
  <!-- 环境与核心依赖 -->
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/CUDA-12.1%2B-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="CUDA">
  <br><br>
  <!-- 核心第三方库 -->
  <img src="https://img.shields.io/badge/NumPy-1.24.0%2B-4DABCF?style=flat-square&logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/SciPy-1.10.0%2B-8CAAE6?style=flat-square&logo=scipy&logoColor=white" alt="SciPy">
  <img src="https://img.shields.io/badge/OpenCV-headless_%7C_4.8.0%2B-5C3EE8?style=flat-square&logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/scikit--learn-1.3.0%2B-F7931E?style=flat-square&logo=scikit-learn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/joblib-1.3.0%2B-FFB000?style=flat-square&logo=python&logoColor=white" alt="joblib">
  <img src="https://img.shields.io/badge/pyceres-2.6.0%2B-00A98F?style=flat-square" alt="pyceres">
  <img src="https://img.shields.io/badge/PySide6-6.5.0%2B-41CD52?style=flat-square&logo=qt&logoColor=white" alt="PySide6">
  <img src="https://img.shields.io/badge/Matplotlib-3.7.0%2B-11557C?style=flat-square&logo=matplotlib&logoColor=white" alt="Matplotlib">
  <img src="https://img.shields.io/badge/psutil-5.9.0%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="psutil">
  <br><br>
  <!-- 核心功能模块 -->
  <img src="https://img.shields.io/badge/GUI-PySide6-41CD52?style=flat-square&logo=qt&logoColor=white" alt="GUI">
  <img src="https://img.shields.io/badge/SfM-OpenCV_%7C_COLMAP_%7C_pyceres-5C3EE8?style=flat-square&logo=opencv&logoColor=white" alt="SfM">
  <img src="https://img.shields.io/badge/Rendering-Real_Time-FF4500?style=flat-square" alt="Rendering">
  <br><br>
  <!-- 兼容性与许可证 -->
  <img src="https://img.shields.io/badge/Platform-Windows_%7C_Linux_%7C_macOS-0078D4?style=flat-square&logo=windows&logoColor=white" alt="Platform">
  <img src="https://img.shields.io/badge/License-Apache_2.0-1E90FF?style=flat-square&logo=apache&logoColor=white" alt="License">
  <br><br>
  <!-- 社区动态（自动实时更新） -->
  <img src="https://img.shields.io/github/stars/Chi-Blaze-B/3D-Gaussian-Splatting-Reconstruction?style=flat-square&color=yellow&logo=github" alt="Stars">
  <img src="https://img.shields.io/github/forks/Chi-Blaze-B/3D-Gaussian-Splatting-Reconstruction?style=flat-square&color=blue&logo=github" alt="Forks">
  <img src="https://img.shields.io/github/issues/Chi-Blaze-B/3D-Gaussian-Splatting-Reconstruction?style=flat-square&color=red&logo=github" alt="Issues">
  <img src="https://img.shields.io/github/last-commit/Chi-Blaze-B/3D-Gaussian-Splatting-Reconstruction?style=flat-square&color=green&logo=github" alt="Last Commit">
</p>

本项目用于将**视频或图片文件夹**重建为三维模型。输入一段环绕物体或场景拍摄的视频或一组照片，程序将输出一个 `.ply` 文件（常用的三维模型文件格式）；使用支持 3D Gaussian Splatting（3DGS，三维高斯泼溅）的查看器打开，即可旋转、缩放查看重建结果。官方查看器及安装说明见 <https://github.com/graphdeco-inria/gaussian-splatting>。也可通过搜索“3DGS 在线查看器 / Gaussian Splatting viewer”选择在线查看器，上传 `.ply` 文件进行浏览。

处理流程：抽帧 / 整理图片集 → 相机位姿估计（内置 SfM 或 COLMAP）→ 稀疏点云初始化 3D 高斯 → 训练 → 导出 `.ply`。内置 SfM 模块复用自已有的 SfM 稀疏重建项目并针对 3DGS 流程做了定制，详见下文“内置 SfM 模块说明”。

## 主要特性

- **视频 / 图片集两种输入**：视频自动抽帧（均匀 / 智能 / 两阶段采样），图片文件夹按文件名自然排序读取；支持运行缓存复用与断点续训。
- **内置 SfM 与 COLMAP 双位姿后端**：默认使用内置增量式 SfM（ORB / SIFT 特征，另含实验性 RootSIFT；支持回环检测、位姿图优化、全局匹配与径向畸变自标定），也可切换外部 COLMAP。
- **3D Gaussian Splatting 训练**：默认使用 NVRTC 逐瓦片光栅化后端，不可用时回退纯 PyTorch 逐像素后端；支持自适应密度控制、球谐 0～3 阶、焦距自校准与检查点恢复。
- **硬件自适应配置**：按设备可用显存与帧分辨率自动推导高斯数量上限与渲染参数，CPU 模式使用保守档位；可用 `--show-config` 查看实际配置。
- **图形界面**：PySide6 暗色界面，提供帧预览、运行日志、损失曲线与主要参数设置；命令行适合批量处理与脚本调用。

## 安装

运行环境要求 **Python 3.11**。支持使用 NVIDIA GPU（显卡）加速，也支持仅使用 CPU 运行；CPU 模式下处理速度较慢。

1. **获取代码并准备环境**（可选：使用 conda 创建独立的 Python 环境）

   ```bash
   git clone https://github.com/Chi-Blaze-B/3D-Gaussian-Splatting-Reconstruction
   cd 3D-Gaussian-Splatting-Reconstruction
   # 可选：使用 conda 创建独立环境
   conda create -n gs python=3.11
   conda activate gs
   ```

2. **安装 PyTorch**（深度学习框架；根据硬件选择 GPU 版或 CPU 版）

   ```bash
   # GPU（CUDA 12.1）
   pip install torch --index-url https://download.pytorch.org/whl/cu121
   # CPU
   pip install torch --index-url https://download.pytorch.org/whl/cpu
   ```

3. **安装其余依赖**

   ```bash
   pip install -r requirements.txt
   ```

`requirements.txt` 已使用 `opencv-python-headless`，请勿额外安装 `opencv-python`，以免与 PySide6 的 Qt 库冲突。安装 GPU 版 PyTorch 后，**无需**单独安装 CUDA Toolkit（NVIDIA GPU 计算开发工具包），所需运行库已包含在 PyTorch 中。

<details>
<summary><b>可选：预编译 Cython 加速模块（点此展开）</b></summary>

内置 SfM 提供可选的 Cython 加速模块。仓库自带 `sfm_accel.pyd`（CPython 3.11 / win-amd64），**无需**安装 Cython 和编译器；环境或平台不匹配时会自动回退纯 Python，**结果完全一致**，只是慢约 1/3。

- 确认是否启用：启动日志中出现 `[加速] Cython 内核: 已启用 (sfm_accel)`
- 关闭：CLI 加 `--no-accel`，或 GUI 取消勾选“启用 Cython 加速”（结果一致，较慢）
- 自行重编：`pip install cython && python build_accel.py`（需 gcc / MinGW-w64；脚本按当前解释器 ABI 编译并执行导入与投影自检）
- 预编译模块仅依赖 Windows 自带的 UCRT

</details>

**COLMAP（可选）**：COLMAP 是一款独立的 SfM（Structure from Motion，运动恢复结构）工具，用于估计相机位姿（相机在拍摄每张照片时的位置与朝向）。若位姿估计失败、有效位姿过少或拍摄帧数较多，可安装 COLMAP：从 COLMAP 官网或 GitHub Releases 页面下载，并将其所在目录加入系统 `PATH`；随后在图形界面的“位姿估算”中选择 `COLMAP`，或在命令行中使用 `--pose-estimator colmap`。启用 COLMAP 后，内置 SfM 的特征描述子、初始焦距猜测等选项不参与主位姿估计（例外：`--sampling-mode two-stage` 抽帧时的粗位姿估计仍使用 `--feature-type`）。

## 图形界面（GUI）

在项目目录下运行：

```bash
python gui.py
```

1. 在左侧“输入类型”中选择“视频文件”或“图片集（文件夹）”，并选择对应的输入文件或目录。输出文件默认为 `output.ply`，工作目录默认为 `./workdir`，通常保持默认值即可。
2. 其余参数可保持默认值：默认训练 **1000 轮**，球谐（SH，用于表现随视角变化的光照与反光）阶数为 **3**，并开启自动微调焦距（在训练中校正相机焦距）。“高斯上限”默认按显卡可用显存与帧分辨率自动估算（向上取整到万；不使用 GPU 的 CPU 模式保持保守档位），一般无需修改；如遇显存不足可手动下调。
3. 向下滚动左侧栏，点击 **“▶ 开始重建”**；右侧的“帧预览 / 运行日志 / 损失曲线”标签页可用于查看输入帧、运行日志与训练损失。
4. 训练完成后，在输出路径获取 `.ply` 文件，并使用支持 3DGS 的查看器打开（参见上文中的官方查看器链接或在线查看器）。

训练过程中可点击 **“■ 停止”** 中断，当前进度会被保存。下次使用同一工作目录再次点击“开始重建”时，程序将自动从上次进度继续训练。

## 命令行接口（CLI）

全部参数可通过 `python cli.py --help` 查看。

```bash
# 视频 → 三维模型
python cli.py --video input.mp4 --output output.ply

# 图片文件夹 → 三维模型
python cli.py --images ./photos --output output.ply

# 图片集：使用 SIFT 特征匹配、初始焦距估计与 SH 3
python cli.py --images ./photos --output output.ply --feature-type sift --use-focal-guess --sh-degree 3

# 中断后续训（仍需提供原始输入）
python cli.py --video input.mp4 --resume-dir ./workdir --output output.ply

# 视频：两阶段智能采样 + COLMAP 位姿估计
python cli.py --video input.mp4 --output output.ply --sampling-mode two-stage --pose-estimator colmap

# 关闭内置 SfM 的无标定径向畸变自标定（避免第二遍重建）
python cli.py --images ./photos --output output.ply --no-self-calibrate

# 查看硬件自适应渲染配置（--video 仅为占位参数，无需实际存在；路径存在时按真实输入与 --scale 后的分辨率计算）
python cli.py --video input.mp4 --device auto --show-config
```

CLI 与 GUI 的默认训练设置不同：命令行默认训练 3000 轮、SH 阶数 0，且关闭焦距自校准（`--train-focal` 默认关闭）；图形界面默认训练 1000 轮、SH 阶数 3，并开启自动微调焦距。图形界面适合一般使用，命令行适合批量处理与脚本调用。

以下按功能分组列出全部 36 个参数。标注“仅内置 SfM 生效”的参数仅作用于内置 SfM，在 `--pose-estimator colmap` 下不参与主位姿估计。

### 输入与输出

| 参数 | 作用 | 默认值 | 适用范围 |
|------|------|--------|----------|
| `--video` | 输入视频文件路径（与 `--images` 二选一） | 必填其一 | 视频输入；与 `--images` 互斥 |
| `--images` | 输入图片集文件夹路径（与 `--video` 二选一）；仅读取顶层目录中的 `jpg/jpeg/png/bmp/tif/tiff/webp` 图片，按文件名自然排序，至少 2 张 | 必填其一 | 图片集输入；与 `--video` 互斥 |
| `--output` | 输出 `.ply` 文件路径 | `output.ply` | 视频与图片集均适用 |
| `--workdir` | 中间文件与检查点的工作目录 | `./workdir` | 视频与图片集均适用；指定 `--resume-dir` 时被其覆盖 |

### 帧提取

| 参数 | 作用 | 默认值 | 适用范围 |
|------|------|--------|----------|
| `--sampling-mode` | 视频帧采样策略：`uniform` 均匀采样；`smart` 基于光流与清晰度；`two-stage` 结合粗位姿视差、光流与纹理 | `uniform` | 仅视频输入生效 |
| `--fps` | 目标帧率，用于按原视频帧率换算目标帧数；结果受 `--min-frames`、`--max-frames` 与视频总帧数限制 | `15.0` | 仅视频输入生效 |
| `--scale` | 画面缩放系数，取值大于 0 且不超过 1（如 `0.5` 表示宽高各缩小为一半） | `None`（视频 `0.5`；图片集 `1.0`） | 视频与图片集均适用 |
| `--min-frames` | 最少提取帧数，作为目标帧数的下界 | `30` | 仅视频输入生效 |
| `--max-frames` | 最多帧数：视频为抽取帧数上限；图片集图片数超过该值时按顺序均匀抽取 | `200` | 视频与图片集均适用 |

### 位姿估计（内置 SfM 与 COLMAP）

| 参数 | 作用 | 默认值 | 适用范围 |
|------|------|--------|----------|
| `--pose-estimator` | 相机位姿估计后端：`opencv` 为内置增量式 SfM；`colmap` 为外部 COLMAP（需已安装并加入 `PATH`）；COLMAP 下内置 SfM 专属开关不参与主位姿估计（`--feature-type` 仍用于 `two-stage` 粗位姿估计） | `opencv` | 视频与图片集均适用 |
| `--feature-type` | 特征描述子类型：`orb` 速度较快；`sift` 更稳定；`rootsift` 为实验性选项，暂不建议使用 | `orb` | 仅内置 SfM 生效；`two-stage` 抽帧的粗位姿估计亦使用 |
| `--use-focal-guess` | 以 1.0×图像长边作为初始像素焦距（约 53° 长边方向视场角）传给位姿估计器；图片集建议开启 | `False`（关闭） | 仅内置 SfM 生效 |
| `--no-loop` | 关闭回环检测；短序列或纯前向拍摄可关闭，以加速并降低误回环风险 | `False`（回环检测开启） | 仅内置 SfM 生效 |
| `--no-pgo` | 关闭位姿图优化；无回环时收益有限 | `False`（位姿图优化开启） | 仅内置 SfM 生效 |
| `--global-matching` | 启用全局匹配扩展；需回环检测开启且关键帧数达到 15（完成 BoW 训练后生效） | `False`（关闭） | 仅内置 SfM 生效；需未指定 `--no-loop` |
| `--no-self-calibrate` | 关闭无标定输入时的径向畸变 k1 自标定；关闭后可避免第二遍重建 | `False`（自标定开启） | 仅内置 SfM 生效 |
| `--self-calib-iter` | 在自标定第二遍后进一步估计残余 k1，超过阈值时执行第三遍；会增加耗时 | `False`（关闭） | 仅内置 SfM 生效 |
| `--rot-edge-weight` | 两视图旋转一致性边权重；`0` 表示关闭 | `None`（内部默认 `100`） | 仅内置 SfM 生效 |
| `--pose-outlier-deg` | 位姿离群检测的角度阈值（单位：度）；`0` 表示关闭 | `None`（内部默认 `12°`） | 仅内置 SfM 生效 |
| `--ba-threads` | BA（pyceres）线程数 | `1` | 仅内置 SfM 生效 |
| `--feat-workers` | 特征提取并行进程数 | `None`（自动） | 仅内置 SfM 生效 |
| `--no-accel` | 关闭 SfM 的 Cython 加速内核，回退纯 Python 实现；结果一致但较慢 | `False`（Cython 加速开启） | 仅内置 SfM 生效 |
| `--pnp-probe` | 开启 PnP 失败帧的只读诊断探针；不改变重建产物 | `False`（关闭） | 仅内置 SfM 生效 |

### 训练

| 参数 | 作用 | 默认值 | 适用范围 |
|------|------|--------|----------|
| `--num-epochs` | 训练轮数 | `3000` | 视频与图片集均适用 |
| `--device` | 运行设备：`auto` 在 CUDA 可用时使用 GPU，否则使用 CPU；也可显式指定 `cpu` 或 `cuda` | `auto` | 视频与图片集均适用；同时决定 `--show-config` 的输出 |
| `--max-gaussians` | 高斯点数量上限（正整数）；不指定时按可用显存与帧分辨率自动计算（NVRTC 默认档位，自动值向上取整到万，可通过 `--show-config` 查看）；显式指定时按其值覆盖自动上限，请自行确认显存足够；显存不足时可调小 | `None`（自动） | 视频与图片集均适用 |
| `--eval-every` | 每 N 轮输出一次损失；首轮与续训首轮也会输出 | `500` | 视频与图片集均适用 |
| `--sh-degree` | 球谐（SH）阶数（取值 0～3）：`0` 仅漫反射，`3` 完整视角相关；数值越高光照与反光细节越丰富，训练略慢 | `0` | 视频与图片集均适用 |
| `--sh-warmup-steps` | 每提升 1 阶球谐所需的步数（每经过该步数升高 1 阶，直至达到 `--sh-degree`；总预热步数为 `--sh-warmup-steps × --sh-degree`）；`0` 表示直接使用 `--sh-degree` | `200` | 视频与图片集均适用；`--sh-degree > 0` 时生效 |
| `--ssim-warmup-steps` | SSIM 权重从 0 线性提升至 `--ssim-weight-max` 的步数；`0` 表示直接使用上限值 | `500` | 视频与图片集均适用 |
| `--ssim-weight-max` | 预热后的 SSIM 权重上限 | `0.2` | 视频与图片集均适用 |
| `--random-background` | 训练时随机使用黑色或白色背景 | `False`（关闭） | 视频与图片集均适用 |
| `--train-focal` | 训练时学习焦距（焦距自校准） | `False`（关闭） | 视频与图片集均适用 |
| `--amp` | 混合精度训练（fp16）；带 Tensor Core 的 NVIDIA 显卡可获得加速，光栅化器保持 fp32 | `False`（关闭） | 仅 CUDA 生效 |

### 续训与诊断

| 参数 | 作用 | 默认值 | 适用范围 |
|------|------|--------|----------|
| `--resume-dir` | 从指定工作目录续训（目录须已存在，并覆盖 `--workdir`）；若目录中已保存训练进度则恢复，否则从头训练；续训时渲染配置按本次运行重新计算（不沿用检查点中的旧上限与半径） | `None` | 续训；仍需提供 `--video` 或 `--images` |
| `--show-config` | 按 `--device` 与输入分辨率打印硬件自适应渲染配置后退出；输入路径不存在时按 1920×1080 参考估算 | `False`（关闭） | 诊断输出；仍需提供 `--video` 或 `--images` 占位参数（无需实际存在） |

## 内置 SfM 模块说明

本项目的内置 SfM 模块（`poses.py` 及其辅助文件）复用自 [SfM-Sparse-and-Dense-Reconstruction](https://github.com/Chi-Blaze-B/SfM-Sparse-and-Dense-Reconstruction)，并针对“视频 / 图片集 → 3DGS 训练”流程做了定制：

- **沿用**：增量式 SfM（ORB / SIFT / RootSIFT 特征、自动选择初始帧对、局部与全局光束法平差）、回环检测与位姿图优化、全局匹配、无标定径向畸变自标定、帧图像缓存与 Cython 加速内核。
- **定制**：接入本项目的视频抽帧与图片集输入、帧 / SfM 元数据与缓存失效判断、LOST / INVALID 帧过滤；为 3DGS 初始化输出关键点 RGB 颜色与观测计数；不包含原项目的 SGBM 稠密重建（MVS）与独立 GUI / CLI。
- **Cython 加速**：沿用同源的 `sfm_accel.pyx` / `sfm_accel.pyd` 加速内核，使用与重编方法见上文“安装”；关闭或环境不匹配时回退纯 Python，结果一致。

## 输入素材建议

**视频或照片的拍摄要求：**

- **帧数或张数**：通常 30～60 帧（张）即可；长序列可使用 100～200 帧以获得更稳定的结果，但处理时间相应增加。视频会自动抽帧，默认最多 200 帧。
- **拍摄方式**：保持相机缓慢、平稳地环绕物体移动，相邻画面重叠度建议达到 **70% 以上**；避免原地仅转动镜头，以及快速移动或突然停止。
- **光线**：保持光照稳定，避免自动曝光与白平衡大幅变化；避免运动模糊，以免降低重建成功率。
- **场景**：拍摄期间物体与人员应尽量保持静止；应从多个角度环绕拍摄，未拍到的表面在重建结果中将为空白。

**图片文件夹（`--images` 或图形界面的“图片集”）：**

- 支持 `jpg / jpeg / png / bmp / tif / tiff / webp` 格式，仅读取该文件夹顶层的图片，不读取子文件夹。
- 按文件名自然排序（例如 `img2` 排在 `img10` 之前），建议使用 `0001.jpg`、`0002.jpg` 等连续命名。
- 至少需要 2 张图片；超过 200 张时程序会自动均匀抽取，可通过 `--max-frames` 调整上限。
- 建议使用同一台相机、同一分辨率拍摄。

**路径要求**：建议工作目录使用仅包含英文字母、数字等 ASCII 字符的路径，避免中文或特殊字符。

## 常见问题

- **内置 SfM 与 COLMAP 如何选择**：内置 SfM 无需额外安装，默认即可使用；若位姿估计失败、有效位姿过少、帧数较多或希望获得更稳定的位姿，可安装 COLMAP 并在 GUI 中将“位姿估算”设为 COLMAP，或在 CLI 中使用 `--pose-estimator colmap`。COLMAP 后端下内置 SfM 的专属参数不参与主位姿估计。
- **提示“有效位姿太少”或“有效位姿过少”**：表示程序无法为足够多的照片确定拍摄时的相机位姿（位置与朝向）。可尝试：① 使用 `--feature-type sift`（图形界面中将“特征描述子”设为 SIFT）；② 降低拍摄移动速度，提高相邻画面的重叠度；③ 安装 COLMAP 并将其设为位姿估计工具。
- **提示显存不足（CUDA out of memory）**：表示显卡内存不足。高斯数量上限已默认按可用显存与帧分辨率自动计算；如仍不足，可调小 `--max-gaussians`，或将 `--scale` 进一步调小（视频默认 0.5，可降至 0.25；图片集默认 1.0，可降至 0.5）。图形界面遇到显存不足时会自动降低高斯数量上限并重新训练当前轮次（下调后的上限会同步到界面并在续训时保留）；命令行需手动调整。
- **训练速度较慢**：可减少训练轮数（`--num-epochs`）或减少帧数。使用 CPU 训练速度较慢；检测到 NVIDIA GPU 时程序会自动使用 GPU，也可通过 `--device cuda` 显式指定。
- **训练中断后如何续训**：图形界面中保持同一工作目录，再次点击“开始重建”即可自动续训；命令行中通过 `--resume-dir ./workdir` 指向原工作目录，同时仍需提供原来的 `--video` 或 `--images`。续训时会按当前设备、帧分辨率与本次指定的参数重新确定渲染配置（半径与高斯上限），不再沿用旧检查点中保存的保守档位。
- **画面中存在运动物体（如行人、车辆、飘动的树叶）**：运动物体会导致重影或变形。3DGS 仅适用于静态场景，拍摄时应避免画面中出现运动物体。
- **玻璃、镜面、金属等反光表面**：当前方法对此类表面的重建效果有限；更换拍摄角度或场景通常更有效。

## 许可证与致谢

本项目基于 Apache-2.0 许可证发布。

内置 SfM 与 Cython 加速模块复用自另一个项目 [SfM-Sparse-and-Dense-Reconstruction](https://github.com/Chi-Blaze-B/SfM-Sparse-and-Dense-Reconstruction)，并按本项目流程做了定制。

感谢 3D Gaussian Splatting 原论文作者、开源贡献者，以及 PyTorch、OpenCV、NumPy、SciPy、scikit-learn、pyceres、PySide6、matplotlib 等开源项目。

如遇问题或有改进建议，可提交 Issue 或 Pull Request。
