# 四摄像头行人轨迹融合

**Multicamera Trajectory Fusion** combines four synchronized pedestrian streams on a shared map. It uses per-view YOLOv8 and ByteTrack, translation stabilization, geometric fusion and short-lived global tracks.

![合成演示。右侧四个机位产生四个观测，左侧地图显示融合后的两条轨迹。](docs/preview.png)

四个机位拍到同一片区域时，一个行人会同时出现在不同画面。本项目将检测框底边中心变换到统一的像素坐标系，合并同时刻的近邻观测，输出每个临时编号的路径及其来源机位。

## 快速运行

建议在独立的 Python 3.11 环境中运行。演示使用程序生成的几何图形和观测值，无须模型、摄像头或网络服务。

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux 请改用 source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py --demo --output runs/demo
python -m unittest discover -s tests -v
```

输出目录须为空。重复执行时换一个目录名。程序不打开图形窗口，OpenCV 需支持 MP4V 编码。使用原始视频时，先安装下列依赖并准备可信的本地 YOLOv8n 权重。模型的类别 0 必须为行人。

```bash
python -m pip install -r requirements-yolo.txt
python main.py --input data --weights data/yolov8n.pt --config cameras.json --limit 30 --output runs/check
```

将 `A.mp4`、`B.mp4`、`C.mp4`、`D.mp4` 放在 `data/` 下。四路必须是恒定且相同的帧率。逐帧读取，到任一路结束或读取失败时停止。不会根据音频或时间戳自动对时。

## 标定与同步

复制 [cameras.json](cameras.json) 调整参数，通过 `--config` 传入文件。默认配置保留原实验四路 960 × 540 画面及 2990 × 1281 全景画布。

| 字段 | 含义 |
| --- | --- |
| `frame_size` | 原视频宽、高。更换机位或裁切后重新标定 |
| `start_frame` | 启动前跳过的帧数。以共同事件对齐各路起始时刻 |
| `corners` | 同一地平面内的四个像素点，按目标矩形左上、右上、右下、左下排列 |
| `plane_size` 和 `origin` | 投影矩形的尺寸和左上角全局坐标。各机位应使用一致的比例与方向 |
| `stabilize` | 对首帧执行 ORB 匹配，以中位位移校正平移抖动。默认仅 C 路开启，纹理不足时沿用上一次位移 |

背景由首帧投影生成，重叠区域取均值。画布内超出标定矩形的观测仍可能参与融合。请用重叠区域的固定地标复核配准误差，校准后再调整门限。

## 融合与接力

1. 同一组最多接收每个机位的一次观测，组内任意两点距离须小于 `merge_radius`（120 像素）。对坐标取平均，防止连续近邻将相距很远的目标串在一起。
2. 将观测和现存轨迹之间的距离排序，在 `match_radius`（150 像素）内做贪心一对一匹配。用 `alpha`（0.3）对新位置做指数平滑。
3. 超过 `max_missed`（15 帧）后移除轨迹。丢失后恢复时不跨缺失帧画连线。

这里的全局 ID 是短时空间关联结果。拥挤、遮挡、交叉运动、同步误差或镜头旋转都可能导致误合并或换号。算法不做身份识别，输出不能直接当作真实人数或米制距离。

## 输出与复核

- `preview.mp4` 和 `preview.png` 展示整个过程及最后一帧。视频按输入帧率写出，不含音频。
- `tracks.csv` 按帧导出轨迹。`frame` 从 0 开始，`seconds` 是相对视频时间，坐标原点在左上角，向右和向下为正。
- `trajectories.png` 只保留轨迹图层。`summary.json` 在成功结束时写入。
- `--limit 30` 处理最多 30 帧，默认处理到输入结束。`--device cpu` 为默认值，已安装兼容 CUDA 环境时可指定 `--device 0`。

[原实验主脚本](docs/prototype.md)保留了早期实现及参数，便于对照。公开仓库只附合成预览。原视频、个人材料、模型权重和真实轨迹未随仓库分发。请只处理获准使用的视频，分享输出前检查画面与轨迹数据。第三方依赖及模型沿用其各自的许可条件。

CSV 中的 `global_id` 只在当前运行内有效，`map_x/map_y` 是平滑后的坐标，`sources` 记录本次贡献观测的机位。摘要依次统计原始观测、有效投影、融合后的逐帧记录及累计分配的 ID 数量。

## 验证记录

| 输入 | 每路帧数 | 有效投影 | 融合记录 | 分配 ID 数 |
| --- | ---: | ---: | ---: | ---: |
| 内置合成场景 | 101 | 327 | 202 | 2 |
| 本机四路原视频片段 | 30 | 103 | 62 | 3 |

本机使用 Python 3.9.25、OpenCV 4.8.1、NumPy 1.26.4、Ultralytics 8.3.0 和 PyTorch 2.8.0 CPU。计数用于复核流程，未用真实标注评估精度。测试覆盖机位切换、低纹理防抖、同机位排重、帧率不一致、轨迹过期和视频解码。
