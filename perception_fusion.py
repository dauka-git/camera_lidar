import os
import glob
import argparse
import numpy as np
import cv2
from collections import deque

try:
    from ultralytics import YOLO
except ImportError:
    raise ImportError("Install ultralytics:  pip install ultralytics")

try:
    from filterpy.kalman import KalmanFilter
except ImportError:
    raise ImportError("Install filterpy:  pip install filterpy")



def parse_calib(calib_path: str) -> dict:
    
    matrices = {}
    with open(calib_path, "r") as file:
        for line in file:
            line = line.strip()
            if not line or ":" not in line:
                continue
            key, values = line.split(":", 1)
            key = key.strip()
            vals = np.array([float(v) for v in values.split()])

            if key in ("P0", "P1", "P2", "P3"):
                matrices[key] = vals.reshape(3, 4)
            elif key == "R_rect":
                matrices["R_rect"] = vals.reshape(3, 3)
            elif key == "Tr_velo_cam":
                matrices["Tr_velo_cam"] = vals.reshape(3, 4)
            

    R4 = np.eye(4)
    R4[:3, :3] = matrices["R_rect"]
    matrices["R_rect_4x4"] = R4

    T4 = np.eye(4)
    T4[:3, :] = matrices["Tr_velo_cam"]
    matrices["Tr_velo_cam_4x4"] = T4

    return matrices


def load_lidar(bin_path: str) -> np.ndarray:
    
    pts = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4)
    return pts


def project_lidar_to_image(pts_lidar: np.ndarray,
                            calib: dict,
                            img_h: int,
                            img_w: int):
    
    front_mask = pts_lidar[:, 0] > 0
    pts = pts_lidar[front_mask]

    pts_h = np.hstack([pts[:, :3], np.ones((len(pts), 1))]).T   # (4, N)

    cam_pts = calib["R_rect_4x4"] @ calib["Tr_velo_cam_4x4"] @ pts_h  # (4, N)

    depth = cam_pts[2]                   # Z in camera frame
    in_front = depth > 0
    cam_pts = cam_pts[:, in_front]
    depth   = depth[in_front]

    img_pts = calib["P2"] @ cam_pts      # (3, N)
    img_pts /= img_pts[2]                # normalisation  by w

    u = img_pts[0].astype(int)
    v = img_pts[1].astype(int)

    # Keep only points inside the image bounds
    in_bounds = (u >= 0) & (u < img_w) & (v >= 0) & (v < img_h)
    u, v, depth = u[in_bounds], v[in_bounds], depth[in_bounds]

    uv = np.stack([u, v], axis=1)
    return uv, depth


def depth_to_color(depth: np.ndarray,
                   min_d: float = 2.0,
                   max_d: float = 60.0) -> np.ndarray:
    
    # we restrict points to capture only cars

    norm = np.clip((depth - min_d) / (max_d - min_d), 0, 1)
    cmap = (norm * 255).astype(np.uint8)
    colors = cv2.applyColorMap(cmap.reshape(-1, 1), cv2.COLORMAP_JET)
    return colors.reshape(-1, 3)


def overlay_lidar_on_image(img: np.ndarray,
                            uv: np.ndarray,
                            depth: np.ndarray,
                            radius: int = 2) -> np.ndarray:
    """Draw depth-coloured LiDAR dots on a copy of img."""
    out = img.copy()
    colors = depth_to_color(depth)
    for (u, v), (b, g, r) in zip(uv, colors):
        cv2.circle(out, (int(u), int(v)), radius, (int(b), int(g), int(r)), -1)
    return out



def detect_cars(model, img: np.ndarray, conf_thresh: float = 0.4):
    """
    Run YOLOv8 on img.
    Returns list of (x1, y1, x2, y2, conf, cls_name) for vehicle classes.
    2=car, 5=bus, 7=truck
    """
    results = model(img, verbose=False)[0]
    boxes = []
    class_names = {2: "car", 5: "bus", 7: "truck"}
    for box in results.boxes:
        cls_id = int(box.cls[0])
        conf   = float(box.conf[0])
        if cls_id in class_names and conf >= conf_thresh:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cls_name = class_names[cls_id]
            boxes.append((int(x1), int(y1), int(x2), int(y2), conf, cls_name))
    return boxes


def associate_lidar_with_box(uv: np.ndarray,
                              depth: np.ndarray,
                              pts_lidar_cam: np.ndarray,
                              box):
   
    x1, y1, x2, y2 = box
    in_box = (
        (uv[:, 0] >= x1) & (uv[:, 0] <= x2) &
        (uv[:, 1] >= y1) & (uv[:, 1] <= y2)
    )
    return pts_lidar_cam[in_box]


def estimate_3d_centroid(cam_pts: np.ndarray,
                          z_threshold
                    : float = 0.3) -> np.ndarray | None:
    
    
    # this dataset was taken from KITTI where +Y is directed downwards
    # so we restrict by this z_threshold
    
    cam_pts = cam_pts[cam_pts[:,1]< z_threshold]
    if len(cam_pts) < 5:
        return None
    
    clean = cam_pts.copy()
    for axis in range(3):
        q1,q3 = np.percentile(clean[:, axis], [25,75])
        iqr= q3-q1
        clean = clean[(clean[:, axis] >= q1 -1.5*iqr) & (clean[:, axis] <= q3 + 1.5*iqr)]
        
    return np.median(clean, axis=0) if len(clean) >= 5 else None


def compute_all_cam_pts(pts_lidar: np.ndarray, calib: dict,
                         img_h: int, img_w: int,
                         x_threshold: float = 50,
                         z_threshold: float = -1.4):
    
    front_mask = pts_lidar[:, 0] > 0
    pts = pts_lidar[front_mask]

    pts = pts[pts[:, 0] < x_threshold]

    pts = pts[pts[:, 2] > z_threshold]
    
    pts_h = np.hstack([pts[:, :3], np.ones((len(pts), 1))]).T

    cam_h = calib["R_rect_4x4"] @ calib["Tr_velo_cam_4x4"] @ pts_h   # (4,N)
    depth_all = cam_h[2]
    in_front  = depth_all > 0
    cam_h     = cam_h[:, in_front]
    depth_all = depth_all[in_front]

    img_pts = calib["P2"] @ cam_h
    img_pts /= img_pts[2]
    u = img_pts[0].astype(int)
    v = img_pts[1].astype(int)

    in_bounds = (u >= 0) & (u < img_w) & (v >= 0) & (v < img_h)
    u, v         = u[in_bounds],          v[in_bounds]
    depth_valid  = depth_all[in_bounds]
    cam3d        = cam_h[:3, in_bounds].T   # (M, 3)  X,Y,Z in cam frame

    uv = np.stack([u, v], axis=1)
    return uv, depth_valid, cam3d



# Typical car dimensions in metres (L × W × H)
# i just took these values in approximation
CAR_L, CAR_W, CAR_H = 4.5, 2.0, 1.6


def build_cuboid_corners(centroid: np.ndarray,
                          length=CAR_L,
                          width=CAR_W,
                          height=CAR_H) -> np.ndarray:
    
    cx, cy, cz = centroid

    hl, hw, hh = length / 2, width / 2, height / 2

    
    corners = np.array([
        [cx - hl, cy, cz - hw],  # 0 bottom-left-front
        [cx + hl, cy, cz - hw],  # 1 bottom-right-front
        [cx + hl, cy, cz + hw],  # 2 bottom-right-back
        [cx - hl, cy, cz + hw],  # 3 bottom-left-back
        [cx - hl, cy - hh, cz - hw],  # 4 top-left-front
        [cx + hl, cy - hh, cz - hw],  # 5 top-right-front
        [cx + hl, cy - hh, cz + hw],  # 6 top-right-back
        [cx - hl, cy - hh, cz + hw],  # 7 top-left-back
    ])
    return corners


CUBOID_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0),   # bottom face
    (4, 5), (5, 6), (6, 7), (7, 4),   # top face
    (0, 4), (1, 5), (2, 6), (3, 7),   # vertical pillars
]


def project_corners_to_image(corners_3d: np.ndarray,
                              calib: dict) -> np.ndarray | None:
    
    corners_h = np.hstack([corners_3d,
                            np.ones((len(corners_3d), 1))]).T   # (4,8)
    img_pts = calib["P2"] @ corners_h   # (3,8)

    if np.any(img_pts[2] <= 0):
        return None

    img_pts /= img_pts[2]
    uv = img_pts[:2].T.astype(int)   # (8,2)
    return uv


def draw_cuboid(img: np.ndarray,
                uv_corners: np.ndarray,
                color=(0, 255, 0),
                thickness=2) -> np.ndarray:
    out = img
    for i, j in CUBOID_EDGES:
        pt1 = tuple(uv_corners[i])
        pt2 = tuple(uv_corners[j])
        out = cv2.line(out, pt1, pt2, color, thickness)
    return out

def build_cuboid_from_lidar(cam_pts: np.ndarray):
    min_xyz = np.percentile(cam_pts, 5, axis=0)
    max_xyz = np.percentile(cam_pts, 95, axis=0) 
    centroid = (max_xyz + min_xyz)/2
    
    size = max_xyz - min_xyz
    
    size = np.clip(size, [2.0, 1.0, 1.0], [6.0, 3.0, 2.5])
    return centroid, size


class KalmanTracker:

    def __init__(self):
        self.kf = KalmanFilter(dim_x=6, dim_z=3)  # state: [x,y,z,vx,vy,vz], measurement: [x,y,z]
        
        # Transition matrix (constant velocity)
        self.kf.F = np.array([
            [1, 0, 0, 1, 0, 0],  # x' = x + vx
            [0, 1, 0, 0, 1, 0],  # y' = y + vy
            [0, 0, 1, 0, 0, 1],  # z' = z + vz
            [0, 0, 0, 1, 0, 0],  # vx' = vx
            [0, 0, 0, 0, 1, 0],  # vy' = vy
            [0, 0, 0, 0, 0, 1]   # vz' = vz
        ])
        
        # Measurement matrix (measure position only)
        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0]
        ])
        
        self.kf.R = np.eye(3) * 0.1
        
        self.kf.Q = np.eye(6) * 0.01
        
        self.kf.P *= 1000
        
        self.initialized = False

    def initialize(self, centroid: np.ndarray):
        """Initialize with first centroid."""
        self.kf.x = np.array([centroid[0], centroid[1], centroid[2], 0, 0, 0])
        self.initialized = True

    def predict(self) -> np.ndarray:
        """Predict next state and return position."""
        if not self.initialized:
            return np.array([0, 0, 0])
        self.kf.predict()
        return self.kf.x[:3]

    def update(self, centroid: np.ndarray):
        """Update with new measurement."""
        if not self.initialized:
            self.initialize(centroid)
        else:
            self.kf.update(centroid)


def draw_label(img, text, origin, color=(0, 255, 0),
               font_scale=0.55, thickness=1, font=cv2.FONT_HERSHEY_SIMPLEX):
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = origin
    cv2.rectangle(img, (x, y - th - baseline - 2),
                  (x + tw, y + baseline), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), font, font_scale, color, thickness,
                cv2.LINE_AA)


def sorted_frames(folder: str, ext: str) -> list[str]:
    paths = sorted(glob.glob(os.path.join(folder, f"*.{ext}")))
    if not paths:
        raise FileNotFoundError(
            f"No .{ext} files found in '{folder}'")
    return paths



def run(rgb_dir: str,
        lidar_dir: str,
        calib_path: str,
        output_path: str = "output.mp4",
        validation_frame_path: str = "validation_overlay.png",
        conf_thresh: float = 0.5,
        smooth_window: int = 5,
        fps: int = 5,
        yolo_model: str = "yolov8n.pt"):

    print("[INFO] Loading calibration …")
    calib = parse_calib(calib_path)

    print(f"[INFO] Loading YOLO model: {yolo_model} …")
    model = YOLO(yolo_model)

    rgb_paths   = sorted_frames(rgb_dir,   "png")
    lidar_paths = sorted_frames(lidar_dir, "bin")

    if len(rgb_paths) != len(lidar_paths):
        print(f"[WARN] Frame count mismatch: "
              f"{len(rgb_paths)} RGB vs {len(lidar_paths)} LiDAR. "
              f"Using min({len(rgb_paths)}, {len(lidar_paths)}).")
    n_frames = min(len(rgb_paths), len(lidar_paths))
    print(f"[INFO] Processing {n_frames} frames …")

    writer = None

    trackers: dict[int, KalmanTracker] = {}

    for idx in range(n_frames):
        rgb_path   = rgb_paths[idx]
        lidar_path = lidar_paths[idx]

        img = cv2.imread(rgb_path)
        if img is None:
            print(f"[WARN] Cannot read {rgb_path}, skipping.")
            continue
        h, w = img.shape[:2]

        pts_lidar = load_lidar(lidar_path)

        # ── project LiDAR ────────────────────────────
        uv, depth, cam3d = compute_all_cam_pts(pts_lidar, calib, h, w)

        # ── Validation image (first frame only) ──────────────
        if idx == 0:
            val_img = overlay_lidar_on_image(img, uv, depth)
            cv2.imwrite(validation_frame_path, val_img)
            print(f"[INFO] Validation overlay saved → {validation_frame_path}")

        frame_out = img.copy()
        frame_out = overlay_lidar_on_image(frame_out, uv, depth, radius=1)

        boxes = detect_cars(model, img, conf_thresh)

        for slot, box in enumerate(boxes):
            x1, y1, x2, y2, conf, cls_name = box

            cv2.rectangle(frame_out, (x1, y1), (x2, y2), (255, 128, 0), 2)

            cam_pts_in = associate_lidar_with_box(uv, depth, cam3d, (x1, y1, x2, y2))
            centroid   = estimate_3d_centroid(cam_pts_in)

            if centroid is None:
                cv2.putText(frame_out, "No LiDAR pts",
                            (x1, y1 - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.3,
                            (0, 0, 255), 1, cv2.LINE_AA)
                continue

            if slot not in trackers:
                trackers[slot] = KalmanTracker()
            trackers[slot].update(centroid)
            smooth_c = trackers[slot].kf.x[:3]

            X, Y, Z = smooth_c
            distance = float(np.sqrt(X**2 + Y**2 + Z**2))

            corners_3d = build_cuboid_corners(smooth_c)
            uv_corners = project_corners_to_image(corners_3d, calib)

            if uv_corners is not None:
                frame_out = draw_cuboid(frame_out, uv_corners,
                                        color=(0, 255, 0), thickness=2)

            label = (f"{cls_name}  D:{distance:.1f}m  "
                     f"X:{X:+.1f}  Y:{Y:+.1f}  Z:{Z:.1f}  "
                     f"pts:{len(cam_pts_in)}  conf:{conf:.2f}")
            draw_label(frame_out, label, (x1, max(y1 - 12, 14)),
                       color=(0, 255, 0))

        if writer is None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

        writer.write(frame_out)

        if (idx + 1) % 10 == 0 or idx == n_frames - 1:
            print(f"  [{idx+1:04d}/{n_frames}] processed")

    if writer:
        writer.release()
    print(f"[INFO] Output video saved → {output_path}")


def parse_args():
    p = argparse.ArgumentParser(
        description="3D LiDAR-Camera Fusion & Object Localisation")
    p.add_argument("--rgb",       default="data/rgb_frames",
                   help="Folder with RGB .png frames")
    p.add_argument("--lidar",     default="data/lidar_frames",
                   help="Folder with LiDAR .bin frames")
    p.add_argument("--calib",     default="calib.txt",
                   help="Path to calib.txt")
    p.add_argument("--output",    default="output.mp4",
                   help="Output video path")
    p.add_argument("--validation", default="validation_overlay.png",
                   help="Validation overlay image path")
    p.add_argument("--conf",      default=0.4,  type=float,
                   help="YOLO confidence threshold (default 0.4)")
    p.add_argument("--smooth",    default=5,    type=int,
                   help="Moving-average window size (default 5)")
    p.add_argument("--fps",       default=5,    type=int,
                   help="Output video FPS (default 5)")
    p.add_argument("--model",     default="yolov8n.pt",
                   help="YOLO weights file (default yolov8n.pt)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        rgb_dir              = args.rgb,
        lidar_dir            = args.lidar,
        calib_path           = args.calib,
        output_path          = args.output,
        validation_frame_path= args.validation,
        conf_thresh          = args.conf,
        smooth_window        = args.smooth,
        fps                  = args.fps,
        yolo_model           = args.model,
    )