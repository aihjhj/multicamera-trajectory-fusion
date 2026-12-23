# 初版实现存档

下面保留原实验的主脚本，供核对算法、标定点和参数。已去掉本地视频原名和进程级 OpenMP 环境覆盖（如适用）。初版依赖固定素材名与图形窗口，会写入固定文件名。当前可执行入口为仓库根目录的 `main.py`。

```python
import os



import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict

# --- 1. 坐标与尺寸配置 (完美融入 Cam D) ---
VIDEO_PATHS = {'A': 'A.mp4', 'B': 'B.mp4', 'C': 'C.mp4', 'D': 'D.mp4'}
BACKGROUND_PATH = 'final_stitch_four_images_v4.jpg'  # 对应 v7 版本的四图背景

GLOBAL_OFFSETS = {
    'A': (1603, 296),
    'B': (1437, 296),
    'C': (0, 496),
    'D': (1880, 0)
}

# 输出尺寸格式：(width, height)
OUT_SIZES = {
    'A': (470, 985),
    'B': (450, 700),
    'C': (1750, 484),
    'D': (1110, 640)
}

SRC_PTS = {
    'A': np.array([(495, 48), (831, 46), (920, 545), (7, 404)], dtype="float32"),
    'B': np.array([(322, 66), (616, 60), (802, 279), (116, 293)], dtype="float32"),
    'C': np.array([(211, 323), (650, 375), (0, 415), (14, 329)], dtype="float32"),
    'D': np.array([(250, 270), (656, 151), (913, 252), (414, 482)], dtype="float32")
}

# --- 2. 多视角融合与追踪参数 ---
DIST_THRESHOLD = 120  # 空间聚类距离门限
GLOBAL_MATCH_DIST = 150  # 上帝视角接力关联距离
MAX_MISSED_FRAMES = 15  # 容忍丢失帧数
EMA_ALPHA = 0.3  # 轨迹平滑系数


# --- 3. 辅助运算函数 ---
def get_matrix(cam_id):
    dst = np.array([[0, 0], [OUT_SIZES[cam_id][0] - 1, 0],
                    [OUT_SIZES[cam_id][0] - 1, OUT_SIZES[cam_id][1] - 1],
                    [0, OUT_SIZES[cam_id][1] - 1]], dtype="float32")
    return cv2.getPerspectiveTransform(SRC_PTS[cam_id], dst)


def preprocess_gray(img):
    """ 防抖专用的灰度预处理 """
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def filter_matches(kp1, kp2, matches, ratio=0.75):
    """ 防抖专用的特征点双比值过滤 """
    p1, p2 = [], []
    for m, n in matches:
        if m.distance < ratio * n.distance:
            p1.append(kp1[m.queryIdx].pt)
            p2.append(kp2[m.trainIdx].pt)
    return np.array(p1), np.array(p2)


def main():
    print(">>> 正在启动四位一体上帝视角追踪大脑...")

    # 动态加载 A, B, C, D 四路 YOLO 检测模型
    models = {k: YOLO('yolov8n.pt') for k in VIDEO_PATHS}

    # 打开四个视频流
    caps = {}
    for k, v in VIDEO_PATHS.items():
        cap = cv2.VideoCapture(v)
        if not cap.isOpened():
            print(f"error {k}: {v}")
            return
        caps[k] = cap

    # 预计算四路透视变换矩阵
    matrices = {k: get_matrix(k) for k in VIDEO_PATHS}

    bg_img = cv2.imread(BACKGROUND_PATH)
    if bg_img is None:
        print(f"error {BACKGROUND_PATH}，way is fake！")
        return

    # 初始化轨迹画布
    trajectory_layer = np.zeros_like(bg_img)

    # 全局追踪数据结构
    global_tracks = {}
    next_global_id = 0

    # =======================================================
    # 🌟 核心继承：初始化 Cam C 的实时防抖基准 (第一帧)
    # =======================================================
    print(">>> Инициализация опорного кадра стабилизации для Cam C...")
    ret_c, first_frame_c = caps['C'].read()
    if not ret_c:
        print("Критическая ошибка: видеопоток Cam C пуст, сбой инициализации стабилизации！")
        return

    h_c, w_c, _ = first_frame_c.shape
    stab_detector = cv2.ORB_create(nfeatures=2000)
    stab_matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    img1g_c = preprocess_gray(first_frame_c)
    kp1_c, desc1_c = stab_detector.detectAndCompute(img1g_c, None)

    # 缓存上一次的偏移量以备特征丢失时进行平滑处理
    last_dx_c, last_dy_c = 0.0, 0.0

    # 将 Cam C 的视频指针回滚到开头，确保后续循环正确处理
    caps['C'].set(cv2.CAP_PROP_POS_FRAMES, 0)
    # =======================================================

    print(">>> Четыре видеопотока готовы. Запуск покадрового выполнения интегрированной синхронизации и отслеживания...")
    frame_idx = 0

    while True:
        frame_idx += 1
        frames = {}

        # 1. 四路并发读取视频帧
        for k, cap in caps.items():
            ret, frame = cap.read()
            if ret:
                frames[k] = frame

        # 只要任何一路视频流结束，即停止主循环
        if len(frames) < 4:
            print(">>> Воспроизведение одного или всех видеопотоков завершено.")
            break

        # =======================================================
        # 🌟 核心继承：执行 Cam C 实时帧的灰度变换与防抖对齐
        # =======================================================
        frame_c_raw = frames['C']
        img_gray_c = preprocess_gray(frame_c_raw)
        kp2_c, desc2_c = stab_detector.detectAndCompute(img_gray_c, None)

        if desc2_c is None or len(desc2_c) < 2:
            dx_c, dy_c = last_dx_c, last_dy_c
        else:
            raw_matches = stab_matcher.knnMatch(desc1_c, trainDescriptors=desc2_c, k=2)
            p1_c, p2_c = filter_matches(kp1_c, kp2_c, raw_matches)

            if len(p1_c) >= 4:
                dp_c = p2_c - p1_c
                dx_c = np.median(dp_c[:, 0])
                dy_c = np.median(dp_c[:, 1])
                last_dx_c, last_dy_c = dx_c, dy_c
            else:
                dx_c, dy_c = last_dx_c, last_dy_c

        # 应用仿射矩阵矫正抖动，边缘由纯黑（0,0,0）填充
        M_c = np.float32([[1, 0, -dx_c], [0, 1, -dy_c]])
        stabilized_frame_c = cv2.warpAffine(
            frame_c_raw, M_c, (w_c, h_c),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0)
        )
        frames['C'] = stabilized_frame_c
        # =======================================================

        candidates = []

        # --- 步骤 1：遍历四路摄像头（A, B, C, D），提取观测样本并投影 ---
        for cam_id in ['A', 'B', 'C', 'D']:
            frame = frames[cam_id]
            # persist=True 开启本地跟踪，classes=[0] 仅过滤“行人”
            results = models[cam_id].track(frame, persist=True, classes=[0],
                                           verbose=False, conf=0.3, iou=0.45, imgsz=640,
                                           tracker="bytetrack.yaml")
            frames[cam_id] = results[0].plot()

            if results[0].boxes is not None and results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                for box in boxes:
                    # 踩地脚部中心坐标作为世界坐标转换的参考基准点 (cx, cy)
                    cx, cy = (box[0] + box[2]) / 2, box[3]
                    pt_raw = np.array([[cx, cy]], dtype="float32").reshape(-1, 1, 2)
                    pt_warped = cv2.perspectiveTransform(pt_raw, matrices[cam_id])[0][0]

                    # 叠加全局偏置，对齐到上帝视角大画布
                    gx = int(round(pt_warped[0] + GLOBAL_OFFSETS[cam_id][0]))
                    gy = int(round(pt_warped[1] + GLOBAL_OFFSETS[cam_id][1]))

                    # 边界安全拦截
                    if 0 <= gx < bg_img.shape[1] and 0 <= gy < bg_img.shape[0]:
                        candidates.append({'cam': cam_id, 'pt': (gx, gy)})

        # --- 步骤 2：空间聚类 (四视角融合，抑制重叠盲区的双重计数) ---
        clusters = []
        for cand in candidates:
            assigned_cluster = None
            for cluster in clusters:
                is_close = any(
                    np.hypot(cand['pt'][0] - c['pt'][0], cand['pt'][1] - c['pt'][1]) < DIST_THRESHOLD for c in cluster)
                has_same_cam = any(c['cam'] == cand['cam'] for c in cluster)
                # 只有距离小于门限且该聚类中没有来自同路相机的目标时，才执行合并
                if is_close and not has_same_cam:
                    assigned_cluster = cluster
                    break
            if assigned_cluster is not None:
                assigned_cluster.append(cand)
            else:
                clusters.append([cand])

        merged_observations = []
        for cluster in clusters:
            avg_x = int(np.mean([c['pt'][0] for c in cluster]))
            avg_y = int(np.mean([c['pt'][1] for c in cluster]))
            merged_observations.append((avg_x, avg_y))

        # --- 步骤 3：上帝视角接力分配逻辑 ---
        unmatched_obs = list(merged_observations)

        for gid in list(global_tracks.keys()):
            track = global_tracks[gid]
            last_pt = track['history'][-1]

            best_dist = float('inf')
            best_obs = None

            # 匈牙利近邻算法简化分配
            for obs in unmatched_obs:
                dist = np.hypot(obs[0] - last_pt[0], obs[1] - last_pt[1])
                if dist < best_dist:
                    best_dist = dist
                    best_obs = obs

            if best_dist < GLOBAL_MATCH_DIST:
                # 使用一阶低通 EMA 滤波器平滑全局轨迹
                smooth_x = int(EMA_ALPHA * best_obs[0] + (1 - EMA_ALPHA) * last_pt[0])
                smooth_y = int(EMA_ALPHA * best_obs[1] + (1 - EMA_ALPHA) * last_pt[1])
                current_pt = (smooth_x, smooth_y)

                track['history'].append(current_pt)
                track['missed'] = 0
                unmatched_obs.remove(best_obs)

                # 在大地图轨迹层上绘制历史连线
                prev_pt = track['history'][-2]
                cv2.line(trajectory_layer, prev_pt, current_pt, track['color'], 4)
                cv2.circle(trajectory_layer, current_pt, 2, track['color'], -1)
            else:
                track['missed'] += 1
                if track['missed'] > MAX_MISSED_FRAMES:
                    del global_tracks[gid]

        # --- 步骤 4：处理全新进场的目标 ---
        for obs in unmatched_obs:
            global_tracks[next_global_id] = {
                'history': [obs],
                'missed': 0,
                'color': (np.random.randint(50, 255), np.random.randint(50, 255), np.random.randint(50, 255))
            }
            next_global_id += 1

        # 2. 图像混合与多窗口渲染显示
        final_view = cv2.addWeighted(bg_img, 0.7, trajectory_layer, 1.0, 0)

        # 显示总览上帝轨迹大图
        cv2.imshow("Global Trajectory Map (4 Cameras)", cv2.resize(final_view, (1000, 500)))

        # 2x2 格局或分立窗口展示四路相机画面
        cv2.imshow("Cam A", cv2.resize(frames['A'], (300, 200)))
        cv2.imshow("Cam B", cv2.resize(frames['B'], (300, 200)))
        cv2.imshow("Cam C (Stabilized)", cv2.resize(frames['C'], (300, 200)))
        cv2.imshow("Cam D", cv2.resize(frames['D'], (300, 200)))  # 实时展示新加入的D路

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # 3. 资源统一释放
    for cap in caps.values():
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
```
