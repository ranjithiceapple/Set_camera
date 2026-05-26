#  set_camera.py  — Camera Alignment Tool

# SECTION 1: IMPORTS

import cv2
import numpy as np
import xml.etree.ElementTree as ET
import posixpath
import os
import subprocess
import tkinter as tk
from dataclasses import dataclass, field
from typing import List, Optional
from datetime import datetime
from pygrabber.dshow_graph import FilterGraph

import media_station_utils as msu
from prysm_cli_mod import prysmCLI

# SECTION 2: CONSTANTS / CONFIGURATION

CONFIG_PATH  = r"C:\JavaWall\MediaStationTunerConfig.xml"
DCC_PATH     = r"C:\Apps\digiCamControl\CameraControlCmd.exe"
CAPTURE_PATH = r"Y:\Mahesh\focus_images"

BOARD_MARKER_H_PX  = 60
COLUMN_MARKER_H_PX = 60

NIKON_FOCAL_MM    = 35.0
NIKON_SENSOR_W_MM = 23.5
NIKON_CAM_W       = 1280
NIKON_CAM_H       = 720

ARUCO_DICT   = cv2.aruco.DICT_4X4_50
ROTATE_CYCLE = ["None", "Clockwise", "Counterclockwise"]

# SECTION 3: DATACLASSES / APP STATE

@dataclass
class AppState:
    rotate_dir: str   = "None"
    scale:      float = 0.9
    rows:       int   = 1
    start_col:  int   = 1
    process:    str   = ""
    threshold:  int   = 1000
    mode:       str   = "board"
    debug:      bool  = False


@dataclass
class MarkerDetection:
    corners: list                    = field(default_factory=list)
    ids:     Optional[np.ndarray]    = None


@dataclass
class FocusResult:
    score:  float = 0.0
    passed: bool  = False

# SECTION 4: CONFIG LOADER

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

# SECTION 5: HARDWARE SERVICES

class HardwareManager:
    def __init__(self):
        self.num_col   = int(Config.get_entry("Communications", "WallCols", "8"))
        ms1_ip         = Config.get_entry("Communications", "MediaStation1IPAddress", "None")
        ms2_ip         = Config.get_entry("Communications", "MediaStation2IPAddress", "None")
        self.ms2_start = int(Config.get_entry("Communications", "Ms2FirstColumn", "6"))

        self.two_ms = ms2_ip != "None"
        self.stub1  = prysmCLI(f"{ms1_ip}:50051")
        self.stub2  = prysmCLI(f"{ms2_ip}:50051") if self.two_ms else None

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
        iso      = str(Config.get_entry(process, "ISO", "100"))
        shutter  = str(Config.get_entry(process, "Shutter", "1/1.3"))
        aperture = str(Config.get_entry(process, "Aperture", "16"))
        if not os.path.exists(DCC_PATH):
            print("Error: CameraControl CLI missing.")
            return
        cmd    = [DCC_PATH, "/iso", iso, "/shutter", shutter, "/aperture", aperture]
        status = subprocess.run(cmd, capture_output=True, text=True)
        if status:
            print(f"Camera parameters applied: ISO {iso}, Aperture {aperture}, Exposure_time {shutter}")
        else:
            print("Camera parameters not applied")

# SECTION 6: VISION SERVICES

class ArucoDetectorService:
    def __init__(self):
        aruco_dict     = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
        params         = cv2.aruco.DetectorParameters()
        self._detector = cv2.aruco.ArucoDetector(aruco_dict, params)

    def detect(self, gray) -> MarkerDetection:
        corners, ids, _ = self._detector.detectMarkers(gray)
        return MarkerDetection(
            corners=list(corners) if corners is not None else [],
            ids=ids,
        )

    def filter_by_ids(self, detection: MarkerDetection, valid_ids) -> MarkerDetection:
        if not detection.corners or detection.ids is None or valid_ids is None:
            return detection
        mask    = np.isin(detection.ids.flatten(), valid_ids)
        corners = [c for c, m in zip(detection.corners, mask) if m]
        ids     = detection.ids[mask]
        return MarkerDetection(corners=corners, ids=ids)


class CheckerboardDetector:

    GRID_SIZE = (4, 3)
    @staticmethod
    def auto_canny(gray, sigma=0.33):
        median = np.median(gray)
        low = int(max(0, (1.0 - sigma) * median))
        high = int(min(255, (1.0 + sigma) * median))
        return cv2.Canny(gray, low, high)

    @staticmethod
    def detect_in_roi(gray, x1, y1, x2, y2):
        roi = gray[y1:y2, x1:x2]
        if roi.size == 0:
            return None
        scale = max(2, int(800 / max(roi.shape)))
        roi_big = cv2.resize(
            roi,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_CUBIC
        )
        roi_big = cv2.equalizeHist(roi_big)
        flags = (
            cv2.CALIB_CB_NORMALIZE_IMAGE |
            cv2.CALIB_CB_EXHAUSTIVE |
            cv2.CALIB_CB_ACCURACY
        )
        ret, corners = cv2.findChessboardCornersSB(
            roi_big,
            CheckerboardDetector.GRID_SIZE,
            flags
        )
        if not ret:
            return None
        corners /= scale
        corners[:, :, 0] += x1
        corners[:, :, 1] += y1
        pts = corners.reshape(-1, 2)
        cols, rows = CheckerboardDetector.GRID_SIZE
        grid = pts.reshape(rows, cols, 2)
        dists = []

        # horizontal spacing
        for r in range(rows):
            for c in range(cols - 1):
                d = np.linalg.norm(
                    grid[r, c + 1] - grid[r, c]
                )
                dists.append(d)

        # vertical spacing
        for r in range(rows - 1):
            for c in range(cols):
                d = np.linalg.norm(
                    grid[r + 1, c] - grid[r, c]
                )
                dists.append(d)
        spacing = np.mean(dists)
        pad = int(spacing * 1.8)
        xmin = int(np.min(pts[:, 0]))
        xmax = int(np.max(pts[:, 0]))
        ymin = int(np.min(pts[:, 1]))
        ymax = int(np.max(pts[:, 1]))
        bx1 = max(0, xmin - pad)
        by1 = max(0, ymin - pad)
        bx2 = min(gray.shape[1], xmax + pad)
        by2 = min(gray.shape[0], ymax + pad)
        board_roi = gray[by1:by2, bx1:bx2]
        block_size = max(11, int(spacing // 2) | 1)
        thresh = cv2.adaptiveThreshold(
            board_roi,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            block_size,
            2
        )
        k = max(3, int(spacing * 0.08))
        kernel = np.ones((k, k), np.uint8)
        thresh = cv2.morphologyEx(
            thresh,
            cv2.MORPH_CLOSE,
            kernel,
            iterations=1
        )
        contours, _ = cv2.findContours(
            thresh,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        if len(contours) == 0:
            return None
        largest = max(
            contours,
            key=cv2.contourArea
        )
        largest[:, 0, 0] += bx1
        largest[:, 0, 1] += by1
        peri = cv2.arcLength(
            largest,
            True
        )
        epsilon = max(
            2,
            peri * 0.015
        )
        border = cv2.approxPolyDP(
            largest,
            epsilon,
            True
        )
        transition_edges = (
            CheckerboardDetector
            .auto_canny(board_roi)
        )
        full_transition = np.zeros_like(gray)

        full_transition[
            by1:by2,
            bx1:bx2
        ] = transition_edges

        return (
            border,
            corners,
            CheckerboardDetector.GRID_SIZE,
            full_transition
        )

    @staticmethod
    def find_boards(frame, num_boards):
        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )
        edges = CheckerboardDetector.auto_canny(gray)
        h, w = gray.shape
        contours, _ = cv2.findContours(
            edges,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        img_area = h * w
        candidates = sorted(
            [
                c for c in contours
                if img_area * 0.0005
                < cv2.contourArea(c)
                < img_area * 0.5
            ],
            key=cv2.contourArea,
            reverse=True
        )
        results = []
        for cnt in candidates:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            dynamic_pad = int(min(bw, bh) * 0.1)
            x1 = max(0, bx - dynamic_pad)
            y1 = max(0, by - dynamic_pad)
            x2 = min(w, bx + bw + dynamic_pad)
            y2 = min(h, by + bh + dynamic_pad)
            cb = CheckerboardDetector.detect_in_roi(
                gray,
                x1, y1,
                x2, y2
            )
            if cb is not None:
                results.append(cb)
            if len(results) >= num_boards:
                break
        return results

class DistanceEstimator:
    _OBJ_PTS = np.array([
        [-0.05 / 2,  0.05 / 2, 0],
        [ 0.05 / 2,  0.05 / 2, 0],
        [ 0.05 / 2, -0.05 / 2, 0],
        [-0.05 / 2, -0.05 / 2, 0],
    ], dtype=np.float32)

    def __init__(self, camera_matrix, dist_coeffs, marker_length_m):
        self.camera_matrix   = camera_matrix
        self.dist_coeffs     = dist_coeffs
        self.marker_length_m = marker_length_m

    def estimate(self, corners):
        if not corners:
            return [], None, None
        rvecs, tvecs = [], []
        for c in corners:
            _, rvec, tvec = cv2.solvePnP(
                self._OBJ_PTS, c[0], self.camera_matrix, self.dist_coeffs)
            rvecs.append(rvec)
            tvecs.append(tvec)
        distances = [float(np.linalg.norm(t)) for t in tvecs]
        return distances, rvecs, tvecs

    def compute_half_px(self, distances, fallback=19):
        if not distances:
            return fallback
        fx       = self.camera_matrix[0, 0]
        avg_dist = float(np.mean(distances))
        return max(5, int((self.marker_length_m * fx) / (2 * avg_dist)))


class FocusAnalyzer:
    def __init__(self, threshold, tolerance=50):
        self.threshold = threshold
        self.tolerance = tolerance

    def score_roi(self, roi) -> float:
        if roi.size == 0:
            return 0.0
        return float(cv2.Laplacian(roi, cv2.CV_64F).var())

    def is_in_focus(self, score: float) -> bool:
        return abs(score - self.threshold) <= self.tolerance

# SECTION 7: OVERLAY / DRAWING

class OverlayDrawer:
    @staticmethod
    def draw_alignment_rect(frame, p1, p2, color=(0, 255, 255), thickness=2):
        cv2.rectangle(frame, p1, p2, color, thickness)

    @staticmethod
    def draw_marker_box(frame, marker_corners, marker_id=None,
                        color=(0, 255, 0), thickness=3):
        m_pts = marker_corners[0].astype(int)
        bx, by, bw, bh = cv2.boundingRect(m_pts)
        cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), color, thickness)
        if marker_id is not None:
            cv2.putText(frame, f"ID:{marker_id}", (bx, by - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    @staticmethod
    def draw_overlap_square(overlay, sq, color):
        cv2.fillPoly(overlay, [sq], color)

    @staticmethod
    def draw_overlap_label(frame, sq, overlap_pct, color):
        cx = int(np.mean(sq[:, 0])) - 25
        cy = int(np.max(sq[:, 1])) + 20
        cv2.putText(frame, f"{overlap_pct:.1f}%", (cx, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    @staticmethod
    def draw_focus_status(frame, score, passed):
        color = (0, 255, 0) if passed else (0, 0, 255)
        cv2.rectangle(frame, (20, 60), (350, 110), color, -1)
        cv2.putText(frame, f"Laplacian: {score:.2f}", (30, 95),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)

    @staticmethod
    def draw_checkerboard(frame,border,cb_corners,grid_size,transition_edges=None):
        cv2.polylines(frame,[border],True,(0, 255, 0),3)
        if transition_edges is not None:
            frame[transition_edges > 0] = (0, 255, 255)
        cv2.drawChessboardCorners(frame,grid_size,cb_corners,True)

    @staticmethod
    def draw_focus_search_box(frame, p1, p2, color=(255, 0, 0), thickness=2):
        cv2.rectangle(frame, p1, p2, color, thickness)

    @staticmethod
    def draw_distance_label(frame, marker_pts_4x2, distance_m):
        cx = int(np.mean(marker_pts_4x2[:, 0]))
        cy = int(np.mean(marker_pts_4x2[:, 1]))
        cv2.putText(frame, f"{distance_m * 100:.1f} cm",
                    (cx - 40, cy - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2)

    @staticmethod
    def draw_grid_rect(frame, p1, p2, color=(0, 255, 255), thickness=3):
        cv2.rectangle(frame, p1, p2, color, thickness)

    @staticmethod
    def draw_process_label(frame, text):
        cv2.putText(frame, text, (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (200, 200, 200), 2)

    @staticmethod
    def blend_overlay(frame, overlay, alpha=0.4):
        return cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0)

# SECTION 8: GEOMETRY HELPERS

def rotate_frame(frame, direction):
    if direction == "Clockwise":
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif direction == "Counterclockwise":
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    return frame


def rotate_frame_back(frame, direction):
    """Inverse rotation to restore display orientation after processing."""
    if direction == "Clockwise":
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    elif direction == "Counterclockwise":
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def save_capture(frame, path=CAPTURE_PATH, prefix="capture"):
    filename = f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    filepath = os.path.join(path, filename)
    cv2.imwrite(filepath, frame)
    print(f"Captured: {filepath}")


def compute_overlap(sq_mask, marker_mask):
    """Fraction of sq_mask area covered by marker_mask."""
    area = cv2.countNonZero(sq_mask)
    if area == 0:
        return 0.0
    inter = cv2.countNonZero(cv2.bitwise_and(sq_mask, marker_mask))
    return inter / area


def create_square(cx, cy, half_px):
    return np.array([
        [cx - half_px, cy - half_px],
        [cx + half_px, cy - half_px],
        [cx + half_px, cy + half_px],
        [cx - half_px, cy + half_px],
    ])


def map_display_point(dx, dy, w, h, disp_w, disp_h, pix_w_mm, pix_h_mm, scale):
    cx = int(w // 2 + (dx - disp_w / 2) * pix_w_mm * scale)
    cy = int(h // 2 + (dy - disp_h / 2) * pix_h_mm * scale)
    return (cx, cy)


def compute_marker_length_m(marker_h_px, pix_h_mm=0.7, pix_w_mm=1.2):
    phys_h_mm   = marker_h_px * pix_h_mm
    marker_w_px = marker_h_px * pix_h_mm / pix_w_mm
    phys_w_mm   = marker_w_px * pix_w_mm
    return round((phys_h_mm + phys_w_mm) / 2 / 1000, 6)


def compute_camera_matrix(frame_w, frame_h, focal_mm, sensor_w_mm):
    fx = (frame_w / sensor_w_mm) * focal_mm
    return np.array([
        [fx,  0.0, frame_w / 2.0],
        [0.0,  fx, frame_h / 2.0],
        [0.0, 0.0,           1.0],
    ], dtype=np.float32)


def get_valid_ids(start_col, num_col):
    base = [0, 3, 4 * (num_col - 1), 3 + 4 * (num_col - 1)]
    return (start_col - 1) * 4 + np.array(base)

# SECTION 9: PROCESSING PIPELINES

class SingleRowPipeline:
    """Board-mode single-row alignment pipeline."""

    DISP_W     = 384
    DISP_H     = 540
    PIX_W_MM   = 1.2
    PIX_H_MM   = 0.7
    MARKER_PAD = 15
    MARKER_SIZE = 60

    def __init__(self, threshold, rotate_dir="None",
                 camera_matrix=None, dist_coeffs=None, marker_length_m=0.042):
        self.rotate_dir = rotate_dir
        self.scale      = 0.63

        self.aruco    = ArucoDetectorService()
        self.checker  = CheckerboardDetector()
        self.focus    = FocusAnalyzer(threshold)
        self.drawer   = OverlayDrawer()
        self.dist_est = (
            DistanceEstimator(camera_matrix, dist_coeffs, marker_length_m)
            if camera_matrix is not None else None
        )

    # Coordinate mapping

    def _map(self, dx, dy, w, h):
        return map_display_point(
            dx, dy, w, h,
            self.DISP_W, self.DISP_H,
            self.PIX_W_MM, self.PIX_H_MM,
            self.scale,
        )

    def _target_centers(self, w, h):
        pad  = self.MARKER_PAD
        m_sz = self.MARKER_SIZE
        m_w  = int(m_sz * (self.PIX_H_MM / self.PIX_W_MM))
        return [
            self._map(pad + m_w // 2,                  pad + m_sz // 2,               w, h),
            self._map(self.DISP_W - m_w // 2 - pad,    pad + m_sz // 2,               w, h),
            self._map(pad + m_w // 2,                   self.DISP_H - m_sz // 2 - pad, w, h),
            self._map(self.DISP_W - m_w // 2 - pad,    self.DISP_H - m_sz // 2 - pad, w, h),
        ]

    # Detection helpers

    def _compute_overlaps(self, detection, target_centers, half_px, h, w):
        """Returns (p1, p2, max_overlap_pct, best_marker_idx) per target."""
        results = []
        for pc in target_centers:
            p1 = (pc[0] - half_px, pc[1] - half_px)
            p2 = (pc[0] + half_px, pc[1] + half_px)

            t_mask = np.zeros((h, w), np.uint8)
            cv2.rectangle(t_mask, p1, p2, 255, -1)
            t_area = cv2.countNonZero(t_mask)

            max_overlap, best_idx = 0.0, -1
            for idx, mc in enumerate(detection.corners):
                m_pts  = mc[0].astype(int)
                m_mask = np.zeros((h, w), np.uint8)
                cv2.fillPoly(m_mask, [m_pts], 255)
                inter   = cv2.countNonZero(cv2.bitwise_and(m_mask, t_mask))
                overlap = (inter / t_area * 100) if t_area > 0 else 0
                if overlap > max_overlap:
                    max_overlap = overlap
                    best_idx    = idx

            results.append((p1, p2, max_overlap, best_idx))
        return results

    def _analyze_center_focus(self, gray, w, h):
        """Detect checkerboard (or fall back to fixed box) at frame center."""
        fp1 = self._map(self.DISP_W // 2 - 80, self.DISP_H // 2 - 80, w, h)
        fp2 = self._map(self.DISP_W // 2 + 80, self.DISP_H // 2 + 80, w, h)

        cb = self.checker.detect_in_roi(gray, fp1[0], fp1[1], fp2[0], fp2[1])
        if cb is not None:
            border, cb_corners, grid_size, transition_edges = cb
            bx_r, by_r, bw_r, bh_r = cv2.boundingRect(
                cb_corners.reshape(-1, 1, 2).astype(np.int32))
            roi = gray[max(0, by_r): by_r + bh_r, max(0, bx_r): bx_r + bw_r]
            return cb, fp1, fp2, roi

        roi = gray[max(0, fp1[1]): min(h, fp2[1]), max(0, fp1[0]): min(w, fp2[0])]
        return None, fp1, fp2, roi

    # Main pipeline

    def process(self, frame):
        frame   = rotate_frame(frame, self.rotate_dir)
        h, w    = frame.shape[:2]
        overlay = frame.copy()
        gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Boundary alignment box
        self.drawer.draw_alignment_rect(
            frame, self._map(0, 0, w, h), self._map(self.DISP_W, self.DISP_H, w, h))

        # Marker detection + distance → half_px
        detection = self.aruco.detect(gray)
        if self.dist_est is not None:
            distances, _, _ = self.dist_est.estimate(detection.corners)
            half_px = self.dist_est.compute_half_px(distances)
        else:
            half_px = 19

        # Overlap squares
        centers  = self._target_centers(w, h)
        overlaps = self._compute_overlaps(detection, centers, half_px, h, w)

        for p1, p2, max_overlap, best_idx in overlaps:
            color = (0, 255, 0) if max_overlap > 75 else (0, 0, 255)
            cv2.rectangle(overlay, p1, p2, color, -1)
            cv2.putText(frame, f"{max_overlap:.1f}%", (p1[0], p1[1] - 5), 1, 1, color, 2)
            if best_idx >= 0 and detection.ids is not None:
                self.drawer.draw_marker_box(
                    frame, detection.corners[best_idx],
                    marker_id=detection.ids[best_idx][0],
                    thickness=4,
                )

        # Focus analysis at center
        cb_result, fp1, fp2, roi = self._analyze_center_focus(gray, w, h)
        if cb_result is not None:
            box_cb, cb_corners, grid_size, transition_edges = cb_result
            self.drawer.draw_checkerboard(frame, box_cb, cb_corners, grid_size, transition_edges)
        else:
            self.drawer.draw_focus_search_box(frame, fp1, fp2)

        if roi.size > 0:
            score = self.focus.score_roi(roi)
            self.drawer.draw_focus_status(frame, score, self.focus.is_in_focus(score))

        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
        return frame


class ColumnAlignmentPipeline:
    """Column-mode multi-row alignment pipeline."""

    COLS = 4

    def __init__(self, state: AppState, camera_matrix, dist_coeffs,
                 marker_length_m, valid_ids=None):
        self.state     = state
        self.valid_ids = valid_ids

        self.aruco    = ArucoDetectorService()
        self.checker  = CheckerboardDetector()
        self.focus    = FocusAnalyzer(state.threshold)
        self.dist_est = DistanceEstimator(camera_matrix, dist_coeffs, marker_length_m)
        self.drawer   = OverlayDrawer()

    # Layout helpers

    def _compute_grid_rect(self, w, h):
        aspect_ratio = (2160 / (384 * self.state.rows)) * (0.72 / 1.2)
        rect_w = int(w * self.state.scale)
        rect_h = int(rect_w / aspect_ratio)
        if rect_h > h * self.state.scale:
            rect_h = int(h * self.state.scale)
            rect_w = int(rect_h * aspect_ratio)
        x1 = (w - rect_w) // 2
        y1 = (h - rect_h) // 2
        return x1, y1, x1 + rect_w, y1 + rect_h

    def _build_grid_squares(self, x1, y1, x2, y2, half_px):
        cell_w = (x2 - x1) / self.COLS
        cell_h = (y2 - y1) / self.state.rows
        squares = []
        for r in range(self.state.rows):
            for c in range(self.COLS):
                cx = int(x1 + (c + 0.5) * cell_w)
                cy = int(y1 + (r + 0.5) * cell_h)
                squares.append(create_square(cx, cy, half_px))
        return squares

    # Detection helpers

    def _compute_overlaps(self, squares, detection, h, w):
        """Returns (max_overlap_ratio, fill_color) per grid square."""
        results = []
        for sq in squares:
            sq_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(sq_mask, [sq], 255)

            max_overlap = 0.0
            for mc in (detection.corners or []):
                m_pts  = mc[0].astype(int)
                m_mask = np.zeros((h, w), dtype=np.uint8)
                cv2.fillPoly(m_mask, [m_pts], 255)
                overlap = compute_overlap(sq_mask, m_mask)
                if overlap > max_overlap:
                    max_overlap = overlap

            color = (0, 255, 0) if max_overlap > 0.75 else (0, 0, 255)
            results.append((max_overlap, color))
        return results

    def _focus_region_midpoints(self, detection_all, half_px, h, w):
        """Yield (x_mid, y_mid, sx1, sy1, sx2, sy2) between adjacent markers per row."""
        all_corners = detection_all.corners
        if not all_corners or len(all_corners) != self.COLS * self.state.rows:
            return []

        centers = [
            (int(np.mean(mc[0][:, 0])), int(np.mean(mc[0][:, 1])))
            for mc in all_corners
        ]
        centers.sort(key=lambda p: p[1])

        regions = []
        for r in range(self.state.rows):
            row = sorted(centers[r * self.COLS: (r + 1) * self.COLS], key=lambda p: p[0])
            for i in range(len(row) - 1):
                x_mid = int((row[i][0] + row[i + 1][0]) / 2)
                y_mid = int((row[i][1] + row[i + 1][1]) / 2)
                search_half = max(half_px * 2, abs(row[i + 1][0] - row[i][0]) // 3)
                sx1 = max(0, x_mid - search_half)
                sy1 = max(0, y_mid - search_half)
                sx2 = min(w, x_mid + search_half)
                sy2 = min(h, y_mid + search_half)
                regions.append((x_mid, y_mid, sx1, sy1, sx2, sy2))
        return regions

    # Drawing helpers

    def _draw_focus_regions(self, frame, gray, regions, half_px, h, w):
        laplacian_scores = []
        for x_mid, y_mid, sx1, sy1, sx2, sy2 in regions:
            cb = self.checker.detect_in_roi(gray, sx1, sy1, sx2, sy2)
            if cb is not None:
                box_cb, cb_corners, grid_size, transition_edges = cb
                self.drawer.draw_checkerboard(frame, box_cb, cb_corners, grid_size, transition_edges)
                bx_r, by_r, bw_r, bh_r = cv2.boundingRect(
                    cb_corners.reshape(-1, 1, 2).astype(np.int32))
                roi = gray[max(0, by_r): by_r + bh_r, max(0, bx_r): bx_r + bw_r]
            else:
                bx1, by1 = x_mid - half_px, y_mid - half_px
                bx2, by2 = x_mid + half_px, y_mid + half_px
                self.drawer.draw_focus_search_box(frame, (bx1, by1), (bx2, by2))
                roi = gray[max(0, by1): by2, max(0, bx1): bx2]

            if roi.size > 0:
                laplacian_scores.append(self.focus.score_roi(roi))

        if laplacian_scores:
            avg_score = float(np.mean(laplacian_scores))
            self.drawer.draw_focus_status(frame, avg_score, self.focus.is_in_focus(avg_score))

    # Main pipeline

    def process(self, frame):
        frame   = rotate_frame(frame, self.state.rotate_dir)
        h, w    = frame.shape[:2]
        overlay = frame.copy()
        gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Marker detection
        detection_all   = self.aruco.detect(gray)
        detection_valid = self.aruco.filter_by_ids(detection_all, self.valid_ids)

        # Distance → half_px (computed once, reused for labels below)
        distances, _, _ = self.dist_est.estimate(detection_all.corners)
        half_px         = self.dist_est.compute_half_px(distances)

        # Grid layout
        x1, y1, x2, y2 = self._compute_grid_rect(w, h)
        self.drawer.draw_grid_rect(frame, (x1, y1), (x2, y2))
        self.drawer.draw_process_label(
            frame, f"Process: {self.state.rows * self.COLS})")

        # Overlap squares
        squares  = self._build_grid_squares(x1, y1, x2, y2, half_px)
        overlaps = self._compute_overlaps(squares, detection_valid, h, w)

        for sq, (max_overlap, color) in zip(squares, overlaps):
            if max_overlap > 0:
                self.drawer.draw_overlap_square(overlay, sq, color)
                self.drawer.draw_overlap_label(frame, sq, max_overlap * 100, color)

        frame = self.drawer.blend_overlay(frame, overlay, alpha=0.4)

        # Valid marker boxes
        if detection_valid.ids is not None:
            for mc in detection_valid.corners:
                self.drawer.draw_marker_box(frame, mc)

        # Focus analysis between adjacent markers
        regions = self._focus_region_midpoints(detection_all, half_px, h, w)
        self._draw_focus_regions(frame, gray, regions, half_px, h, w)

        # Distance labels — only shown when debug is enabled
        if self.state.debug:
            for idx, dist in enumerate(distances):
                self.drawer.draw_distance_label(frame, detection_all.corners[idx][0], dist)

        return rotate_frame_back(frame, self.state.rotate_dir)

# SECTION 10: UI

class ProcessSelector:
    def __init__(self, thresholds):
        self.root = tk.Tk()
        self.root.title("Process Selection")
        self.root.geometry("300x400")
        self.selected_process = None
        self.rotate    = False
        self.mode      = "board"
        self.rows      = 1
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
        tk.Radiobutton(mode_frame, text="Board",  variable=self.mode_var, value="board").pack(side="left", padx=10)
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
        tk.OptionMenu(rotate_frame, self.rotate_var, "Clockwise", "None", "Counterclockwise").pack(side="left")

        tk.Button(self.root, text="Confirm", command=self.on_confirm).pack(pady=10)
        self.root.mainloop()

    def on_confirm(self):
        self.selected_process = self.var.get()
        self.rotate    = self.rotate_var.get()
        self.mode      = self.mode_var.get()
        try:
            self.rows = int(self.rows_var.get())
        except ValueError:
            self.rows = 1
        try:
            self.start_col = int(self.start_col_var.get())
        except ValueError:
            self.start_col = 0
        self.root.destroy()

# SECTION 11: APP HELPERS

def run_single_row(cap, state: AppState, camera_matrix, dist_coeffs, marker_length_m):
    pipeline = SingleRowPipeline(
        state.threshold,
        rotate_dir=state.rotate_dir,
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        marker_length_m=marker_length_m,
    )

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        clean_frame = frame.copy()
        processed   = pipeline.process(frame)
        cv2.imshow("Nikon Alignment", processed)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            save_capture(clean_frame, prefix="cap")
        elif key in (ord('+'), ord('=')):
            pipeline.scale += 0.05
        elif key == ord('-'):
            pipeline.scale = max(0.1, pipeline.scale - 0.05)
        elif key == ord('r'):
            idx = ROTATE_CYCLE.index(pipeline.rotate_dir)
            pipeline.rotate_dir = ROTATE_CYCLE[(idx + 1) % 3]


def run_multi_row(cap, state: AppState, camera_matrix, dist_coeffs,
                  marker_length_m, valid_ids=None):
    pipeline    = ColumnAlignmentPipeline(
        state, camera_matrix, dist_coeffs, marker_length_m, valid_ids=valid_ids)
    window_name = "Cam position window"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    while True:
        ret, frame = cap.read()
        if not ret or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
            break

        clean_frame = frame.copy()
        processed   = pipeline.process(frame)
        cv2.imshow(window_name, processed)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            save_capture(clean_frame, prefix="capture")
        elif key in (ord('+'), ord('=')):
            state.scale += 0.05
        elif key == ord('-') and state.scale > 0.1:
            state.scale -= 0.05
        elif key == ord('r'):
            idx = ROTATE_CYCLE.index(state.rotate_dir)
            state.rotate_dir = ROTATE_CYCLE[(idx + 1) % 3]
        elif key == ord('d'):
            state.debug = not state.debug
            print(f"Debug {'ON' if state.debug else 'OFF'}")

# SECTION 12: MAIN

def main():
    thresholds = Config.get_threshold_lut()
    selector   = ProcessSelector(thresholds)
    if not selector.selected_process:
        return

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
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  NIKON_CAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, NIKON_CAM_H)

    marker_h_px     = BOARD_MARKER_H_PX if selector.mode == "board" else COLUMN_MARKER_H_PX
    marker_length_m = compute_marker_length_m(marker_h_px)
    cam_matrix      = compute_camera_matrix(NIKON_CAM_W, NIKON_CAM_H,
                                            NIKON_FOCAL_MM, NIKON_SENSOR_W_MM)
    d_coeffs        = np.zeros((4, 1), dtype=np.float32)

    state = AppState(
        rotate_dir=selector.rotate,
        scale=0.9,
        rows=selector.rows,
        start_col=selector.start_col,
        process=selector.selected_process,
        threshold=thresholds[selector.selected_process],
        mode=selector.mode,
    )

    try:
        if selector.mode == "board":
            run_single_row(cap, state, cam_matrix, d_coeffs, marker_length_m)
        else:
            ids_arr   = get_valid_ids(state.start_col, state.rows)
            valid_ids = list(ids_arr) if len(ids_arr) != 0 else None
            run_multi_row(cap, state, cam_matrix, d_coeffs, marker_length_m,
                          valid_ids=valid_ids)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
