import cv2
import numpy as np
import argparse
import os


def generate_checkerboard(region_w, region_h, square_size=60, angle=7):
    diag = int(np.sqrt(region_w ** 2 + region_h ** 2))
    checker = np.zeros((diag, diag, 3), dtype=np.uint16)

    num_sq = diag // square_size + 2
    for y in range(num_sq):
        for x in range(num_sq):
            if (x + y) % 2 == 0:
                y0 = y * square_size
                y1 = y0 + square_size
                x0 = x * square_size
                x1 = x0 + square_size
                checker[y0:y1, x0:x1] = (65535, 65535, 65535)

    center = (diag // 2, diag // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(checker, M, (diag, diag), flags=cv2.INTER_NEAREST)

    sy = diag // 2 - region_h // 2
    sx = diag // 2 - region_w // 2
    return rotated[sy:sy + region_h, sx:sx + region_w]


def generate_pattern(
    cols,
    rows=4,
    height=2160,
    cell_width=384,
    square_size=60,
    angle=7,
    pixel_pitch=1.2,
    mode="hybrid",
    dot_dir=""
):
    width = cell_width * cols
    canvas = np.ones((height, width, 3), dtype=np.uint16) * 65535

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

    section_h = height // rows
    section_w = width // cols

    ratio_w = 0.72
    aspect = ratio_w / pixel_pitch

    # Identical checkerboard dimensions for both modes
    checker_w = section_w // 2
    checker_h = section_h // 2
    checker_patch = generate_checkerboard(checker_w, checker_h, square_size, angle)

    if mode == "hybrid":
        # One ArUco marker at the center of each cell (column-major IDs)
        marker_scale = 0.3
        centers = [[None] * cols for _ in range(rows)]

        for r in range(rows):
            for c in range(cols):
                marker_id = c * rows + r  # column-major

                base_size = int(min(section_h, section_w) * marker_scale)
                marker_h = base_size
                marker_w = int(base_size * aspect)

                marker = cv2.aruco.generateImageMarker(aruco_dict, marker_id % 50, base_size)
                marker_resized = cv2.resize(marker, (marker_w, marker_h), interpolation=cv2.INTER_NEAREST)
                marker_16 = marker_resized.astype(np.uint16) * 257
                marker_3ch = np.stack((marker_16, marker_16, marker_16), axis=-1)

                center_y = int((r + 0.5) * section_h)
                center_x = int((c + 0.5) * section_w)

                y1 = center_y - marker_h // 2
                x1 = center_x - marker_w // 2
                y2 = y1 + marker_h
                x2 = x1 + marker_w

                if y1 >= 0 and x1 >= 0 and y2 <= height and x2 <= width:
                    canvas[y1:y2, x1:x2] = marker_3ch
                    centers[r][c] = (center_x, center_y)

        # Checkerboard centred between adjacent row markers
        for r in range(rows - 1):
            for c in range(cols):
                cx_top, cy_top = centers[r][c]
                _, cy_bot = centers[r + 1][c]

                mid_y = (cy_top + cy_bot) // 2
                mid_x = cx_top

                py = mid_y - checker_h // 2
                px = mid_x - checker_w // 2
                canvas[py:py + checker_h, px:px + checker_w] = checker_patch
                cv2.rectangle(canvas, (px, py), (px + checker_w, py + checker_h),
                              (0, 0, 0), 8)

        output_filename = "hybrid.png"

    else:  # hybrid_6x4
        # Four ArUco markers at the corners of each cell (row-major IDs)
        marker_scale = 0.25

        for r in range(rows):
            for c in range(cols):
                marker_id = r * cols + c  # row-major

                y_start = r * section_h
                y_end = y_start + section_h
                x_start = c * section_w
                x_end = x_start + section_w

                base_size = int(min(section_h, section_w) * marker_scale)
                marker_h = base_size
                marker_w = int(base_size * aspect)

                marker = cv2.aruco.generateImageMarker(aruco_dict, marker_id % 50, base_size)
                marker_resized = cv2.resize(marker, (marker_w, marker_h), interpolation=cv2.INTER_NEAREST)
                marker_16 = marker_resized.astype(np.uint16) * 257
                marker_3ch = np.stack((marker_16, marker_16, marker_16), axis=-1)

                margin = int(0.1 * base_size)

                corners = [
                    (y_start + margin,          x_start + margin),
                    (y_start + margin,          x_end - marker_w - margin),
                    (y_end - marker_h - margin, x_start + margin),
                    (y_end - marker_h - margin, x_end - marker_w - margin),
                ]
                for cy, cx in corners:
                    canvas[cy:cy + marker_h, cx:cx + marker_w] = marker_3ch

                # Checkerboard at cell centre
                center_y = y_start + section_h // 2
                center_x = x_start + section_w // 2

                py = center_y - checker_h // 2
                px = center_x - checker_w // 2
                canvas[py:py + checker_h, px:px + checker_w] = checker_patch
                cv2.rectangle(canvas, (px, py), (px + checker_w, py + checker_h),
                              (0, 0, 0), 8)

        output_filename = "hybrid_6x4.png"

    if dot_dir == "":
        dot_dir = "."

    os.makedirs(dot_dir, exist_ok=True)
    output_path = os.path.join(dot_dir, output_filename)
    status = cv2.imwrite(output_path, canvas)

    return status, output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dot_dir",  type=str,   default=".",     help="Output directory")
    parser.add_argument("--num_col",  type=int,   default=1,       help="Number of columns")
    parser.add_argument("--num_row",  type=int,   default=4,       help="Number of rows")
    parser.add_argument("--px_pitch", type=float, default=1.2,     help="Pixel pitch")
    parser.add_argument("--mode",     type=str,   default="hybrid",    choices=["hybrid", "hybrid_6x4"],      help="Pattern mode")

    args = parser.parse_args()

    status, path = generate_pattern(
        cols=args.num_col,
        rows=args.num_row,
        pixel_pitch=args.px_pitch,
        mode=args.mode,
        dot_dir=args.dot_dir,
    )

    if status:
        print(f"Image saved at: {path}")
    else:
        print("Failed to save image")
