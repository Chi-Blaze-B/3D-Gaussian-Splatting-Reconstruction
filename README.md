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
  <img src="https://img.shields.io/badge/PySide6-6.5.0%2B-41CD52?style=flat-square&logo=qt&logoColor=white" alt="PySide6">
  <img src="https://img.shields.io/badge/Matplotlib-3.7.0%2B-11557C?style=flat-square&logo=matplotlib&logoColor=white" alt="Matplotlib">
  <img src="https://img.shields.io/badge/psutil-5.9.0%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="psutil">
  <br><br>

  <!-- 核心功能模块 -->
  <img src="https://img.shields.io/badge/GUI-PySide6-41CD52?style=flat-square&logo=qt&logoColor=white" alt="GUI">
  <img src="https://img.shields.io/badge/SfM-COLMAP_%7C_OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white" alt="SfM">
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

基于 Python 的视频转 3D 高斯泼溅（3DGS）工作流。输入一段视频，输出一个 `.ply` 文件，可用官方 3DGS 查看器（https://github.com/graphdeco-inria/gaussian-splatting ）浏览重建的三维场景。

**核心光栅化器完全基于 PyTorch 实现**，无需编译 CUDA 扩展，支持 SH 0–3 阶球谐函数，排序式逐像素 splat 向量化。整体流程还依赖 OpenCV、SciPy、PySide6、matplotlib、psutil 等库。

- **纯 PyTorch 光栅化器**：无需编译 CUDA 扩展，支持 SH 0–3 阶，开箱即用。
- **鲁棒姿态估计**：内置 ORB/SIFT 增量式 SfM，含 EM-BA、回环检测、PGO、多视图三角化；也可选用 COLMAP 后端。
- **智能采样**：均匀、光流驱动（smart）、两阶段（视差+光流+清晰度）三种策略，含时间覆盖兜底与分层选择。
- **自适应密度控制**：训练中自动分裂/复制/修剪高斯，保护高梯度点。
- **硬件自适应配置**：按实际训练设备自动推导分块、半径与高斯数量上限。
- **暗色主题 GUI**：实时损失曲线、帧预览、日志输出，支持回环/PGO、AMP 等开关。
- **断点续训**：保存完整训练状态，恢复时从上次中断帧继续。
---

## 📦 安装

### 环境要求

- Python 3.11（推荐）
- CUDA 12.1+（可选，CPU 也可运行）

### 步骤

1. **创建 Conda 环境**（可选）
   ```bash
   conda create -n gs python=3.11
   conda activate gs
   ```
2. **安装 PyTorch**
   ```bash
   # GPU 示例（CUDA 12.1）
   pip install torch --index-url https://download.pytorch.org/whl/cu121
   # CPU
   pip install torch --index-url https://download.pytorch.org/whl/cpu
   ```
3. **安装 OpenCV（headless）**
   ```bash
   pip install opencv-python-headless
   ```
   必须使用 headless 版本，避免与 PySide6 的 Qt 库冲突。
4. **安装其他依赖**
   ```bash
   pip install numpy scipy PySide6 matplotlib "psutil>=5.9.0"
   ```
5. **（可选）COLMAP 后端**

   需自行安装 COLMAP 并加入 PATH。`colmap_poses.py` 查找顺序：项目内 `colmap-x64-windows-nocuda/bin/colmap.exe` → 系统 PATH 中的 `colmap`。
6. **克隆仓库**
   ```bash
   git clone https://github.com/Chi-Blaze-B/3D-Gaussian-Splatting-Reconstruction
   ```

## 🚀 使用方式

### 1. 命令行接口（CLI）

基本用法：
```bash
python cli.py --video input.mp4 --output output.ply
```
#### 常用参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--video` | 输入视频路径 | 必填 |
| `--output` | 输出 PLY 文件路径 | `output.ply` |
| `--workdir` | 工作目录 | `./workdir` |
| `--fps` | 采样帧率 | `15.0` |
| `--scale` | 画面缩放（0~1） | `0.5` |
| `--min-frames / --max-frames` | 最少/最多提取帧数 | `30 / 200` |
| `--sampling-mode` | uniform / smart / two-stage | `uniform` |
| `--num-epochs` | 训练轮数 | `3000` |
| `--device` | auto / cpu / cuda | `auto` |
| `--max-gaussians` | 高斯上限；不指定则按设备自动选择 | `None` |
| `--sh-degree` | 球谐阶数（0~3） | `0` |
| `--sh-warmup-steps` | SH 升温步数 | `200` |
| `--ssim-warmup-steps` | SSIM 升温步数 | `500` |
| `--ssim-weight-max` | SSIM 最大权重 | `0.2` |
| `--random-background` | 随机黑白背景 | `False` |
| `--train-focal` | 训练中微调焦距 | `False` |
| `--amp` | 混合精度 fp16（需 CUDA + Volta 架构及以后显卡） | `False` |
| `--pose-estimator` | opencv / colmap | `opencv` |
| `--feature-type` | orb / sift（仅 opencv 后端） | `orb` |
| `--use-focal-guess` | 以 1.0×图像长边作为初始像素焦距（约 53° 长边方向 FOV）传给位姿估计器；仅 `--pose-estimator opencv` 时生效 | `False` |
| `--no-loop` | 关闭回环检测（默认回环检测开启；短序列 / 纯前向拍摄可关闭，加速并减少误回环风险） | 不传时开启 |
| `--no-pgo` | 关闭位姿图优化（默认 PGO 开启；无回环时收益有限，可关闭） | 不传时开启 |
| `--resume-dir` | 从工作目录续训 | `None` |
| `--eval-every` | 每 N 轮打印日志 | `500` |
| `--show-config` | 打印硬件自适应配置后退出 | `False` |
#### 示例

```bash
# 基础用法
python cli.py --video input.mp4 --output out.ply

# 智能采样 + SH3 + 焦距自校准
python cli.py --video input.mp4 --output out.ply --sampling-mode smart --sh-degree 3 --train-focal

# 两阶段采样 + COLMAP
python cli.py --video input.mp4 --output out.ply --sampling-mode two-stage --pose-estimator colmap \
    --sh-degree 3 --random-background --train-focal --max-gaussians 500000

# 短序列 / 纯前向拍摄：关闭回环与 PGO 加速
python cli.py --video input.mp4 --output out.ply --no-loop --no-pgo

# 查看当前设备自适应渲染配置
python cli.py --video input.mp4 --device cuda --show-config
```

### 2. 图形界面（GUI）

启动 GUI：
```bash
python gui.py
```

GUI 提供：

- 视频、输出路径、工作目录选择
- 采样策略、训练轮次、高斯预算等参数配置
- 高斯上限随设备（CPU/CUDA）自动刷新范围与默认值
- 帧缩略图预览、分页浏览
- 帧级和轮次级损失曲线
- 日志输出、中断训练并保存检查点
- “使用初始焦距猜测”开关、随机背景、焦距自校准、AMP 等训练选项
- 回环检测、位姿图优化开关（仅 OpenCV 位姿估计时生效）
- 自动检测 `training_state.pt` 并续训

**注意**：GUI 提供“使用初始焦距猜测”开关，等价于 CLI 的 `--use-focal-guess`，但不支持自定义像素焦距值。GUI 无 `--eval-every` 对应控件，日志全量展示。GUI 通过工作目录自动检测 `training_state.pt` 续训，无需类似 `--resume-dir` 的配置项。GUI 默认值与 CLI 有差异：训练轮次默认 1000（CLI 为 3000）、SH 阶数默认 3（CLI 为 0）、随机背景默认开（CLI 为关）、焦距自校准默认开（CLI 为关）、初始焦距猜测默认开（CLI 为关），以界面为准。回环检测与 PGO 在 GUI 与 CLI 中均默认开启，CLI 可用 `--no-loop` / `--no-pgo` 关闭。

---

## 🧩 核心模块

| 模块 | 功能 |
|------|------|
| `frames.py` | 视频帧提取，支持 uniform / smart / two-stage 采样；时间覆盖兜底与分层选择 |
| `poses.py` | 纯 OpenCV+SciPy 增量式 SfM（ORB/SIFT），含 EM-BA、回环检测、PGO、多视图三角化 |
| `colmap_poses.py` | COLMAP 封装，备选姿态估计后端 |
| `point_cloud.py` | 稀疏点云初始化高斯参数，离群点剔除、kNN 尺度估计、多视图颜色采样 |
| `gaussian.py` | 3DGS 核心：纯 PyTorch 光栅化器、Trainer、自适应密度控制、硬件自适应 |
| `exporter.py` | 导出标准 PLY，兼容官方查看器 |
| `gui.py` | PySide6 暗色主题图形界面 |
| `cli.py` | 命令行入口，集成完整流程 |

## 📋 输入数据要求

### 视角数

| 路径 | 最低视角数 | 推荐视角数 |
|------|-----------|-----------|
| OpenCV（自研 SfM） | 30 帧 | 50~60 帧 |
| COLMAP | 60 帧 | 100~200 帧 |

### 帧间重叠率

- 相邻两帧像素重叠建议 ≥70%。
- `--fps` 越高重叠越大；过高会导致 COLMAP 注册帧过少。
- 运动模糊会降低匹配成功率。

### 曝光 / 白平衡

- 自动曝光/白平衡跳变会干扰 SfM 与 BA，建议锁定或预处理。
- RAW 或手动曝光素材重建上限更高。

### 场景环绕度

- 单面可见只能重建拍摄范围，未拍摄面为空白。
- 360° 环绕建议每 ~30° 至少一个机位。
- 垂直方向缺失会导致地板/天花板欠拟合。

### 分辨率

- 特征匹配建议 ≥480p。
- `--scale 0.5` 时 1080p 训练为 960×540。
- 过高分辨率 + 大量高斯可能 OOM。

### 动态场景

3DGS 假设场景静态。移动物体会产生重影/形变，属于方法边界。
## 🎯 姿态估计后端选择

| 后端 | 命令 | 适用场景 |
|------|------|----------|
| OpenCV + ORB（默认） | `--pose-estimator opencv --feature-type orb` | 纹理丰富，速度最快 |
| OpenCV + SIFT | `--pose-estimator opencv --feature-type sift` | 纹理不足或短序列，更稳健但慢 |
| COLMAP | `--pose-estimator colmap` | 长序列（≥60 帧），质量更高 |

**推荐**：

- 短序列（<60 帧）：OpenCV 后端。
- 长序列（≥60 帧）：优先 COLMAP。
- 不确定：先用默认 OpenCV + ORB。
- 回环检测与 PGO 仅 OpenCV 后端可通过 CLI / GUI 控制；COLMAP 后端使用其自身重建流程。

## 🧠 硬件自适应渲染配置

- `device` 决定分档依据：`cuda` → 显存；`cpu` → 系统内存；`auto` → 自动判断。
- 配置写入 `RenderConfig`：`raster_chunk` / `radius_max` / `max_gaussians` / `source` / `hardware_gb`。
- `--max-gaussians` 只覆盖高斯上限，其余渲染参数不变。
- 查看方式：
  ```bash
  python cli.py --video input.mp4 --device cuda --show-config
  ```

GPU 分档参考：<4GB 150k、<6GB 250k、<8GB 350k、<12GB 500k、<16GB 700k、<24GB 1M、≥24GB 1.5M。  
CPU 分档参考：<8GB 50k、<16GB 100k、<32GB 200k、<64GB 300k、<128GB 400k、≥128GB 600k。

`render_config` 会随检查点保存，续训时同步恢复。

## 📈 训练细节

- **SfM**：ORB/SIFT 增量式，E 矩阵初始化，三角化/PnP 重定位，局部/全局 BA，EM 软内点，回环 BoW+PnP，PGO Huber，多视图 DLT 重三角化，尺度归一化。
- **损失**：`(1 - w_ssim) * L1 + w_ssim * SSIM`，SSIM 权重线性升温。
- **密度控制**：按梯度分位数自适应分裂/复制，修剪低不透明度高斯，保护高梯度高斯。
- **初始稠密化**：高斯少于 2000 时自动 8 倍扩增。
- **学习率衰减**：指数衰减。
- **SH 升温**：前 `sh_warmup_steps` 步逐步提升 SH 阶数。
- **梯度裁剪**：全局范数限制 10.0。
- **光栅化器**：排序式逐像素 splat 向量化，分块控制显存，支持 SH 0–3。
- **混合精度**：`--amp` 仅 CUDA + Tensor Core（Volta 及以后）有收益，默认关闭。
- **帧内存预加载**：训练前预解码为 uint8 RGB，减少磁盘 IO。
- **Loss 发散保护**：单步 loss 超过阈值时保存检查点并中断。
- **焦距自校准**：`--train-focal` 时优化 fx、fy，带步长与漂移限制。
## 💾 断点续训

工作目录保存：

| 文件 | 内容 |
|------|------|
| `frame_paths.txt` | 帧路径列表 |
| `frame_meta.json` | GUI / CLI 写入的帧元数据（video/scale/fps/sampling_mode/feature_type） |
| `intrinsics.npy`、`poses.npy`、`sparse_points.npy` | 内参、位姿、稀疏点云 |
| `gaussian_params.npz` | 初始化高斯参数 |
| `training_state.pt` | 完整训练状态 |
| `best_training_state.pt` | 历史最优训练状态 |
| `sparse_points.ply` | 稀疏点云导出（仅 OpenCV 后端生成，可选，供 MeshLab / CloudCompare 检查） |

恢复训练：
```bash
python cli.py --video input.mp4 --resume-dir ./workdir --output restored.ply
```

恢复时从上次中断帧继续；高斯数不同也可恢复；渲染配置同步恢复。  
`best_loss` 从 `training_state.pt` 恢复；`best_training_state.pt` 仅保存历史最优，恢复流程不会自动读取。

## ⚙️ 高级参数建议

- `--sampling-mode two-stage`：快速运动或视角变化剧烈时使用。
- `--sh-degree 3`：最强视角相关效果，训练时间略增。
- `--max-gaussians`：不指定则按设备自动选择；可手动下调。
- `--train-focal`：运动估计不准时改善几何一致性。
- `--random-background`：提升前景质量，背景透明区域可能受干扰。
- `--feature-type sift`：低纹理 / 短序列更稳健，速度慢。
- `--pose-estimator colmap`：长序列推荐。
- `--no-loop`：短序列 / 纯前向拍摄可关，加速并减少误回环风险。
- `--no-pgo`：无回环时收益有限，可关。

## 📝 注意事项

- 通常 100~200 帧效果较好。
- 长序列优先 COLMAP；短序列 OpenCV 即可。
- GUI 遇到 CUDA OOM 会尝试降低高斯上限并修剪；CLI 需手动降低 `--max-gaussians`。
- 有显卡但想用 CPU 训练时务必显式传 `--device cpu`。
- 启动时自动绑定所有逻辑核心。
- 纯 PyTorch 光栅化器无需编译 CUDA 扩展，完成环境配置即可直接运行。
- `--amp` 仅对 Volta 架构及以后有 Tensor Core 收益，无 Tensor Core 或低端显卡通常收益很小甚至变慢，建议关闭。
- 回环检测与 PGO 默认开启；短序列或纯前向拍摄可关闭以加速。
## ⚠️ 已知限制

- 性能数字因硬件、分辨率、场景而异。
- 动态场景 / 运动物体会产生重影或形变，需 4D-GS 类扩展，目前无计划支持。
- 反射 / 镜面表面偶见重建效果不理想，目前正在优化。
- 训练开销与推理/渲染 FPS 无关；导出的 `.ply` 可用官方 CUDA viewer 实时浏览。

## 📄 许可证

Apache-2.0，欢迎自由使用和修改。

## 🙏 致谢

3D Gaussian Splatting 原始论文与开源代码。  
OpenCV、PyTorch、SciPy、PySide6、matplotlib 等优秀开源库。

如有问题，欢迎提 Issue 或 PR。Happy Splatting!