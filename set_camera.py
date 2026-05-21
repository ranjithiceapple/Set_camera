import cv2
import numpy as np
import xml.etree.ElementTree as ET
import posixpath
import os
import subprocess
import tkinter as tk
from datetime import datetime
from pygrabber.dshow_graph import FilterGraph

import media_station_utils as msu
from prysm_cli_mod import prysmCLI

# ==============================
# Configuration
# ==============================

CONFIG_PATH = r"C:\JavaWall\MediaStationTunerConfig.xml"
DCC_PATH = r"C:\Apps\digiCamControl\CameraControlCmd.exe"

BOARD_MARKER_H_PX  = 60
COLUMN_MARKER_H_PX = 60

NIKON_FOCAL_MM    = 35.0
NIKON_SENSOR_W_MM = 23.5   

class Config:
    @staticmethod
    def get_entry(section_name, entry_name, default_value=None):
        try:
            tree = ET.parse(CONFIG_PATH)
            root = tree.getroot()
            for section in root.findall("section"):
                if section.get("name") == section_name:
                    for entry in section.findall("entry"):
                        if entry.get("name") == entry_name:
                            return entry.text.strip()
            return default_value
        except (FileNotFoundError, ET.ParseError):
            return default_value

    @classmethod
    def get_threshold_lut(cls):
        sections = ["PowerBalance", "SeamBlend", "Mura", "ImageQuality"]
        return {s: int(cls.get_entry(s, "Laplacian", "1000")) for s in sections}

# ==============================
# UI Components
# ==============================

class ProcessSelector:
    def __init__(self, thresholds):
        self.root = tk.Tk()
        self.root.title("Process Selection")
        self.root.geometry("300x400")
        self.selected_process = None
        self.rotate = False
        self.mode = "board"
        self.rows = 1
        self.start_col = 0
        self.thresholds = thresholds

        tk.Label(self.root, text="Select Process Type:", font=("Arial", 10)).pack(pady=10)

        self.var = tk.StringVar(value=list(thresholds.keys())[0])
        for key in thresholds.keys():
            tk.Radiobutton(self.root, text=key, variable=self.var, value=key).pack(anchor="w", padx=40)

        tk.Label(self.root, text="Mode:", font=("Arial", 10)).pack(pady=(10, 0))
        self.mode_var = tk.StringVar(value="board")
        mode_frame = tk.Frame(self.root)
        mode_frame.pack()
        tk.Radiobutton(mode_frame, text="Board", variable=self.mode_var, value="board").pack(side="left", padx=10)
        tk.Radiobutton(mode_frame, text="Column", variable=self.mode_var, value="column").pack(side="left", padx=10)

        rows_frame = tk.Frame(self.root)
        rows_frame.pack(pady=(8, 0))
        tk.Label(rows_frame, text="Num Column:").pack(side="left", padx=(40, 5))
        self.rows_var = tk.StringVar(value="1")
        tk.Entry(rows_frame, textvariable=self.rows_var, width=5).pack(side="left")

        sc_frame = tk.Frame(self.root)
        sc_frame.pack(pady=(4, 0))
        tk.Label(sc_frame, text="Start Column:").pack(side="left", padx=(40, 5))
        self.start_col_var = tk.StringVar(value="1")
        tk.Entry(sc_frame, textvariable=self.start_col_var, width=5).pack(side="left")

        rotate_frame = tk.Frame(self.root)
        rotate_frame.pack(pady=(8, 0))
        tk.Label(rotate_frame, text="Rotate:").pack(side="left", padx=(40, 5))
        self.rotate_var = tk.StringVar(value="None")
        tk.OptionMenu(rotate_frame, self.rotate_var, "Clockwise", "None", "Anticlockwise").pack(side="left")

        tk.Button(self.root, text="Confirm", command=self.on_confirm).pack(pady=10)
        self.root.mainloop()

    def on_confirm(self):
        self.selected_process = self.var.get()
        self.rotate = self.rotate_var.get()   # "Clockwise" | "None" | "Anticlockwise"
        self.mode = self.mode_var.get()
        try:
            self.rows = int(self.rows_var.get())
        except ValueError:
            self.rows = 1
        try:
            self.start_col = int(self.start_col_var.get())
        except ValueError:
            self.start_col = 0
        self.root.destroy()

# ==============================
# Hardware Interface
# ==============================

class HardwareManager:
    def __init__(self):
        self.num_col = int(Config.get_entry("Communications", "WallCols", "8"))
        ms1_ip = Config.get_entry("Communications", "MediaStation1IPAddress", "None")
        ms2_ip = Config.get_entry("Communications", "MediaStation2IPAddress", "None")
        self.ms2_start = int(Config.get_entry("Communications", "Ms2FirstColumn", "6"))

        self.two_ms = ms2_ip != "None"
        self.stub1 = prysmCLI(f"{ms1_ip}:50051")
        self.stub2 = prysmCLI(f"{ms2_ip}:50051") if self.two_ms else None

    def load_wall_image(self, image_filename):
        path = posixpath.join("LowResImages", image_filename)
        for col in range(self.num_col):
            if not self.two_ms or col < self.ms2_start - 1:
                msu.load_wall_pattern(self.stub1, col, path)
            else:
                msu.load_wall_pattern(self.stub2, col - (self.ms2_start - 1), path)
    
    def toggle_mura_off(self):
        return

    @staticmethod
    def find_nikon_index():
        devices = FilterGraph().get_input_devices()
        for i, device in enumerate(devices):
            if "Nikon" in device:
                return i
        return None

    @staticmethod
    def set_camera_params(process):
        iso = str(Config.get_entry(process, "ISO", "100"))
        shutter = str(Config.get_entry(process, "Shutter", "1/1.3"))
        aperture = str(Config.get_entry(process, "Aperture", "16"))
        if not os.path.exists(DCC_PATH):
            print("Error: CameraControl CLI missing.")
            return
        cmd = [DCC_PATH, "/iso", iso, "/shutter", shutter, "/aperture", aperture]
        status = subprocess.run(cmd, capture_output=True, text=True)
        if status: print(f"Camera parameters applied: ISO {iso}, Aperture {aperture}, Exposure_time {shutter}")
        else: print("Camera parameters not applied")

# ==============================
# Distance Estimation
# ==============================

def compute_marker_length_m(marker_h_px, pix_h_mm=0.7, pix_w_mm=1.2):
    phys_h_mm = marker_h_px * pix_h_mm
    marker_w_px = marker_h_px * pix_h_mm / pix_w_mm   # keeps marker square
    phys_w_mm = marker_w_px * pix_w_mm
    return round((phys_h_mm + phys_w_mm) / 2 / 1000, 6)


def compute_camera_matrix(frame_w, frame_h, focal_mm, sensor_w_mm):
    fx = (frame_w / sensor_w_mm) * focal_mm
    return np.array([
        [fx,  0.0, frame_w / 2.0],
        [0.0,  fx, frame_h / 2.0],
        [0.0, 0.0,           1.0]
    ], dtype=np.float32)


def estimate_distance(corners, camera_matrix, dist_coeffs, marker_length_m):
    if not corners:
        return [], None, None
    rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
        corners, marker_length_m, camera_matrix, dist_coeffs
    )
    distances = [float(np.linalg.norm(t)) for t in tvecs]
    return distances, rvecs, tvecs

# ==============================
# Single-row: AlignmentTool  (set_camera_6x4.py — unchanged)
# ==============================

class AlignmentTool:
    def __init__(self, threshold, rotate_dir="None",
                 camera_matrix=None, dist_coeffs=None, marker_length_m=0.042):
        self.threshold = threshold
        self.rotate_dir = rotate_dir   # "Clockwise" | "None" | "Anticlockwise"
        self.scale =   0.63
        self.disp_w, self.disp_h = 384, 540
        self.pix_w_mm, self.pix_h_mm = 1.2, 0.7
        self.camera_matrix = camera_matrix
        self.dist_coeffs   = dist_coeffs
        self.marker_length_m = marker_length_m

        self.aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.detector = cv2.aruco.ArucoDetector(self.aruco_dict)

    def map_pt(self, dx, dy, w, h):
        cx = int(w // 2 + (dx - self.disp_w / 2) * self.pix_w_mm * self.scale)
        cy = int(h // 2 + (dy - self.disp_h / 2) * self.pix_h_mm * self.scale)
        return (cx, cy)

    def process_frame(self, frame):
        if self.rotate_dir == "Clockwise":
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        elif self.rotate_dir == "Anticlockwise":
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)

        h, w = frame.shape[:2]
        overlay = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        cv2.rectangle(frame,
                      self.map_pt(0, 0, w, h),
                      self.map_pt(self.disp_w, self.disp_h, w, h),
                      (0, 255, 255), 2)

        corners, ids, _ = self.detector.detectMarkers(gray)
        m_size, pad = 60, 15
        m_w_pix = int(m_size * (0.7 / 1.2))

        # Compute dynamic half_px from estimated distance
        half_px = 19  # fallback when no markers detected
        if self.camera_matrix is not None and corners:
            distances, _, _ = estimate_distance(
                list(corners), self.camera_matrix, self.dist_coeffs, self.marker_length_m
            )
            if distances:
                avg_dist = float(np.mean(distances))
                fx = self.camera_matrix[0, 0]
                half_px = max(5, int((self.marker_length_m * fx) / (2 * avg_dist)))

        target_centers = [
            (pad + m_w_pix // 2,                   pad + m_size // 2),
            (self.disp_w - m_w_pix // 2 - pad,     pad + m_size // 2),
            (pad + m_w_pix // 2,                   self.disp_h - m_size // 2 - pad),
            (self.disp_w - m_w_pix // 2 - pad,     self.disp_h - m_size // 2 - pad),
        ]

        for i, (tcx, tcy) in enumerate(target_centers):
            pc = self.map_pt(tcx, tcy, w, h)
            p1 = (pc[0] - half_px, pc[1] - half_px)
            p2 = (pc[0] + half_px, pc[1] + half_px)
            max_overlap = 0.0

            t_mask = np.zeros((h, w), np.uint8)
            cv2.rectangle(t_mask, p1, p2, 255, -1)
            t_area = cv2.countNonZero(t_mask)

            if ids is not None:
                
                for i, m_corners in enumerate(corners):
                    m_pts = m_corners[0].astype(int)
                    m_mask = np.zeros((h, w), np.uint8)
                    cv2.fillPoly(m_mask, [m_pts], 255)
                    inter = cv2.countNonZero(cv2.bitwise_and(m_mask, t_mask))
                    current_overlap = (inter / t_area * 100) if t_area > 0 else 0
                    if current_overlap > max_overlap:
                        max_overlap = current_overlap
                        bx, by, bw, bh = cv2.boundingRect(m_pts)
                        cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (0, 255, 0), 4)
                        cv2.putText(frame, f"ID:{ids[i][0]}", (bx, by - 8),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            color = (0, 255, 0) if max_overlap > 75 else (0, 0, 255)
            cv2.rectangle(overlay, p1, p2, color, -1)
            cv2.putText(frame, f"{max_overlap:.1f}%", (p1[0], p1[1] - 5), 1, 1, color, 2)

        fp1 = self.map_pt(self.disp_w // 2 - 80, self.disp_h // 2 - 80, w, h)
        fp2 = self.map_pt(self.disp_w // 2 + 80, self.disp_h // 2 + 80, w, h)
        roi = gray[max(0, fp1[1]):min(h, fp2[1]), max(0, fp1[0]):min(w, fp2[0])]
        if roi.size > 0:
            score = cv2.Laplacian(roi, cv2.CV_64F).var()
            cv2.rectangle(frame, fp1, fp2, (255, 0, 0), 2)
            status_color = (0, 255, 0) if abs(score - self.threshold) <= 50 else (0, 0, 255)
            cv2.rectangle(frame, (20, 60), (350, 110), status_color, -1)
            cv2.putText(frame, f"Laplacian: {score:.2f}", (30, 95),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)

        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
        return frame

# ==============================
# WallRows == 1  (set_camera_6x4.py loop — unchanged)
# ==============================

def run_single_row(cap, threshold, rotate_dir="None",
                   camera_matrix=None, dist_coeffs=None, marker_length_m=0.042):
    tool = AlignmentTool(threshold, rotate_dir=rotate_dir,
                         camera_matrix=camera_matrix, dist_coeffs=dist_coeffs,
                         marker_length_m=marker_length_m)
    _cycle = ["None", "Clockwise", "Anticlockwise"]

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Save clean copy with only rotation applied (no drawings)
        clean_frame = frame.copy()

        processed = tool.process_frame(frame)
        cv2.imshow("Nikon Alignment", processed)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            filename = f"capture_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            cv2.imwrite(filename, clean_frame)
            print(f"Captured: {filename}")
        elif key in (ord('+'), ord('=')):
            tool.scale += 0.05
        elif key == ord('-'):
            tool.scale = max(0.1, tool.scale - 0.05)
        elif key == ord('r'):
            tool.rotate_dir = _cycle[(_cycle.index(tool.rotate_dir) + 1) % 3]

# ==============================
# WallRows > 1  (set_camera.py loop — unchanged)
# ==============================

def run_multi_row(cap, selected_threshold, selected_process, rows=1, valid_ids=None,
                  rotate_dir="None", camera_matrix=None, dist_coeffs=None, marker_length_m=None):
    cols = 4 #4 pcbs
    overlap_ratio_thresh, scale_ = 0.75, 0.9
    aspect_ratio = (2160 / (384 * rows)) * (0.72 / 1.2)

    aruco_detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
        cv2.aruco.DetectorParameters()
    )

    window_name = "Cam position window"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    while True:
        ret, frame = cap.read()
        if not ret or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
            break

        if rotate_dir == "Clockwise":
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        elif rotate_dir == "Anticlockwise":
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)

        clean_frame = frame.copy()   # clean copy before any drawings
        overlay = frame.copy()
        h, w = frame.shape[:2]
        gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners_all, ids_all, _ = aruco_detector.detectMarkers(gray_full)

        corners_for_overlap = corners_all
        ids_for_overlap = ids_all
        if corners_all is not None and ids_all is not None and valid_ids is not None:
            mask = np.isin(ids_all.flatten(), valid_ids)
            corners_for_overlap = [c for c, m in zip(corners_all, mask) if m]
            ids_for_overlap = ids_all[mask]

        distances, _, _ = estimate_distance(
            list(corners_all) if corners_all is not None else [],
            camera_matrix, dist_coeffs, marker_length_m
        )
        fx = camera_matrix[0, 0]
        if distances:
            avg_dist = float(np.mean(distances))
            half_px = max(5, int((marker_length_m * fx) / (2 * avg_dist)))
        else:
            half_px = 19
            


        rect_width = int(w * scale_)
        rect_height = int(rect_width / aspect_ratio)
        if rect_height > h * scale_:
            rect_height = int(h * scale_)
            rect_width = int(rect_height * aspect_ratio)

        x1, y1 = (w - rect_width) // 2, (h - rect_height) // 2
        x2, y2 = x1 + rect_width, y1 + rect_height

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 3)
        # cv2.putText(frame, f"Process: {selected_process} ({selected_threshold})",
        #             (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (200, 200, 200), 2)

        cell_w, cell_h = rect_width / cols, rect_height / rows

        # Overlap boxes — always shown for every grid square
        grid_squares = []
        for r in range(rows):
            for c in range(cols):
                cxg, cyg = int(x1 + (c + 0.5) * cell_w), int(y1 + (r + 0.5) * cell_h)
                grid_squares.append(np.array([
                    [cxg-half_px, cyg-half_px], [cxg+half_px, cyg-half_px],
                    [cxg+half_px, cyg+half_px], [cxg-half_px, cyg+half_px]
                ]))
        cv2.putText(frame, f"Process: {len(grid_squares)})",
                    (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (200, 200, 200), 2)
        for sq in grid_squares:
            sq_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(sq_mask, [sq], 255)
            sq_area = cv2.countNonZero(sq_mask)
            max_overlap = 0.0
            for marker_corners in corners_for_overlap if corners_for_overlap is not None else []:
                marker_pts = marker_corners[0].astype(int)
                m_mask = np.zeros((h, w), dtype=np.uint8)
                cv2.fillPoly(m_mask, [marker_pts], 255)
                inter = cv2.countNonZero(cv2.bitwise_and(m_mask, sq_mask))
                overlap = inter / sq_area if sq_area > 0 else 0
                if overlap > max_overlap:
                    max_overlap = overlap
            if max_overlap > 0:
                fill_color = (0, 255, 0) if max_overlap > overlap_ratio_thresh else (0, 0, 255)
                cv2.fillPoly(overlay, [sq], fill_color)
                cv2.putText(frame, f"{max_overlap*100:.1f}%",
                            (int(np.mean(sq[:, 0])) - 25, int(np.max(sq[:, 1])) + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, fill_color, 2)

        frame = cv2.addWeighted(overlay, 0.4, frame, 0.6, 0)

        # Draw thick green box around valid markers only
        if ids_for_overlap is not None:
            for idx, mc in enumerate(corners_for_overlap):
                m_pts = mc[0].astype(int)
                bx, by, bw, bh = cv2.boundingRect(m_pts)
                cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (0, 255, 0), 3)
                # cv2.putText(frame, f"ID:{ids_for_overlap[idx][0]}", (bx, by - 8),
                #             cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Laplacian — uses ALL detected markers regardless of valid_ids
        if ids_all is not None and len(corners_all) == cols * rows:
            centers = []
            for marker_corners in corners_all:
                marker_pts = marker_corners[0].astype(int)
                mx, my = int(np.mean(marker_pts[:, 0])), int(np.mean(marker_pts[:, 1]))
                centers.append((mx, my))

            laplacian_scores = []
            centers.sort(key=lambda x: x[1])
            for r in range(rows):
                row = sorted(centers[r*cols : (r+1)*cols], key=lambda x: x[0])
                for i in range(len(row) - 1):
                    x_mid, y_mid = int((row[i][0] + row[i+1][0])/2), int((row[i][1] + row[i+1][1])/2)
                    bx1, by1, bx2, by2 = x_mid-30, y_mid-30, x_mid+30, y_mid+30

                    roi = cv2.cvtColor(frame[max(0,by1):by2, max(0,bx1):bx2], cv2.COLOR_BGR2GRAY)
                    if roi.size > 0:
                        laplacian_scores.append(cv2.Laplacian(roi, cv2.CV_64F).var())
                        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (255, 0, 0), 2)

            if laplacian_scores:
                avg_score = np.mean(laplacian_scores)
                status_color = (0, 255, 0) if abs(avg_score - selected_threshold) <= 50 else (0, 0, 255)

                cv2.rectangle(frame, (20, 60), (350, 110), status_color, -1)
                cv2.putText(frame, f"Laplacian: {avg_score:.2f}", (30, 95),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,0), 2)

        distances, _, _ = estimate_distance(
            list(corners_all) if corners_all is not None else [],
            camera_matrix, dist_coeffs, marker_length_m
        )
        fx = camera_matrix[0, 0]
        for idx, dist in enumerate(distances):
            cx = int(np.mean(corners_all[idx][0][:, 0]))
            cy = int(np.mean(corners_all[idx][0][:, 1]))
            cv2.putText(frame, f"{dist*100:.1f} cm",
                        (cx - 40, cy - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2)

        if rotate_dir == "Clockwise":
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        elif rotate_dir == "Anticlockwise":
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        cv2.imshow(window_name, frame)
        key = cv2.waitKey(1) & 0xFF
        _cycle = ["None", "Clockwise", "Anticlockwise"]
        if key in (ord('+'), ord('=')): scale_ += 0.05
        elif key == ord('-') and scale_ > 0.1: scale_ -= 0.05
        elif key == ord('r'): rotate_dir = _cycle[(_cycle.index(rotate_dir) + 1) % 3]
        elif key == ord('c'):
            save_frame = clean_frame.copy()
            filename = f"capture_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            cv2.imwrite(filename, save_frame)
            print(f"Captured: {filename}")
        elif key == ord('q'): break
def get_valid_ids(start_col, num_col):
    base = [0,3,4*(num_col-1),3+4*(num_col-1)]
    return (start_col-1)*4 + np.array(base)
# ==============================
# Main
# ==============================

def main():
    thresholds = Config.get_threshold_lut()
    selector = ProcessSelector(thresholds)
    if not selector.selected_process:
        return

    selected_threshold = thresholds[selector.selected_process]

    hw = HardwareManager()
    hw.set_camera_params(selector.selected_process)
    # hw.toggle_mura_off()

    if selector.mode == "board":
        hw.load_wall_image("hybrid_6x4.png")
    else:
        hw.load_wall_image("hybrid.png")

    cam_idx = hw.find_nikon_index()
    if cam_idx is None:
        raise RuntimeError("Nikon camera not found.")

    cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # Compute calibration values based on selected mode
    marker_h_px = BOARD_MARKER_H_PX if selector.mode == "board" else COLUMN_MARKER_H_PX
    marker_length_m = compute_marker_length_m(marker_h_px)
    cam_matrix     = compute_camera_matrix(1280, 720, NIKON_FOCAL_MM, NIKON_SENSOR_W_MM)
    d_coeffs       = np.zeros((4, 1), dtype=np.float32)

    try:
        if selector.mode == "board":
            run_single_row(cap, selected_threshold, rotate_dir=selector.rotate,
                           camera_matrix=cam_matrix, dist_coeffs=d_coeffs,
                           marker_length_m=marker_length_m)
        else:
            ids_str = get_valid_ids((selector.start_col),(selector.rows))
            valid_ids = list(ids_str) if len(list(ids_str)) != 0 else None
            run_multi_row(cap, selected_threshold, selector.selected_process,
                          rows=selector.rows, valid_ids=valid_ids, rotate_dir=selector.rotate,
                          camera_matrix=cam_matrix, dist_coeffs=d_coeffs,
                          marker_length_m=marker_length_m)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()