import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO


baseline = 0.06

camera_matrix_left = np.array([
    [424.21728927, 0, 341.106753],
    [0, 424.46025962, 250.35323421],
    [0, 0, 1]
])
camera_matrix_right = np.array([
    [438.51005689, 0, 341.88818478],
    [0, 437.93360347, 250.25391254],
    [0, 0, 1]
])
focal_length = camera_matrix_left[0, 0]  # 424.217
cx_left = camera_matrix_left[0, 2]
cy_left = camera_matrix_left[1, 2]
fx_left = camera_matrix_left[0, 0]
fy_left = camera_matrix_left[1, 1]


def compute_3d(u_left, v_left, u_right, v_right):

    disparity = u_left - u_right
    if disparity <= 0:
        return None
    Z = (focal_length * baseline) / disparity
    X = (u_left - cx_left) * Z / fx_left
    Y = (v_left - cy_left) * Z / fy_left
    return X, Y, Z


def match_detections(left_boxes, right_boxes, max_disparity=100):

    matches = []
    for lbox in left_boxes:
        x1_l, y1_l, x2_l, y2_l = lbox
        center_l = ((x1_l + x2_l) / 2, (y1_l + y2_l) / 2)
        best_match = None
        best_y_diff = float('inf')
        for rbox in right_boxes:
            x1_r, y1_r, x2_r, y2_r = rbox
            center_r = ((x1_r + x2_r) / 2, (y1_r + y2_r) / 2)
            if center_r[0] >= center_l[0]:
                continue
            disparity = center_l[0] - center_r[0]
            if disparity > max_disparity:
                continue
            y_diff = abs(center_l[1] - center_r[1])
            if y_diff < best_y_diff:
                best_y_diff = y_diff
                best_match = (lbox, rbox, center_l[0], center_l[1], center_r[0], center_r[1])
        if best_match is not None:
            matches.append(best_match)
    return matches


def main():

    model = YOLO('yolo26n.pt')
    video_path = "stereo_video.mp4"

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("无法打开视频文件，请检查路径。")
        return

    records = []
    frame_idx = 0
    interval = 5

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        print(f"正在处理第 {frame_idx} 帧 ...")


        h, w = frame.shape[:2]
        half_w = w // 2
        frame_left = frame[:, :half_w]
        frame_right = frame[:, half_w:]


        results_left = model(frame_left, classes=0, verbose=False)
        results_right = model(frame_right, classes=0, verbose=False)


        left_boxes = []
        if results_left[0].boxes is not None:
            left_boxes = results_left[0].boxes.xyxy.cpu().numpy()
        right_boxes = []
        if results_right[0].boxes is not None:
            right_boxes = results_right[0].boxes.xyxy.cpu().numpy()

        matches = match_detections(left_boxes, right_boxes)
        for match in matches:
            lbox, rbox, u_l, v_l, u_r, v_r = match
            xyz = compute_3d(u_l, v_l, u_r, v_r)
            if xyz is None:
                continue
            X, Y, Z = xyz
            distance = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)


            x1_l, y1_l, x2_l, y2_l = map(int, lbox)
            cv2.rectangle(frame_left, (x1_l, y1_l), (x2_l, y2_l), (0, 255, 0), 2)
            text = f"Person  X:{X:.2f}m Y:{Y:.2f}m Z:{Z:.2f}m D:{distance:.2f}m"
            cv2.putText(frame_left, text, (x1_l, y1_l - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)


            x1_r, y1_r, x2_r, y2_r = map(int, rbox)
            cv2.rectangle(frame_right, (x1_r, y1_r), (x2_r, y2_r), (0, 255, 0), 2)

            if frame_idx % interval == 0:
                records.append({
                    'Frame': frame_idx,
                    'u_left': u_l,
                    'v_left': v_l,
                    'u_right': u_r,
                    'v_right': v_r,
                    'X (m)': X,
                    'Y (m)': Y,
                    'Z (m)': Z,
                    'Distance (m)': distance
                })


        display = np.hstack((frame_left, frame_right))
        cv2.imshow('Stereo YOLO Localization', display)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


    if records:
        df = pd.DataFrame(records)
        df.to_excel('person_localization_results.xlsx', index=False)
        print(f"\n成功保存 {len(records)} 条记录到 person_localization_results.xlsx")
    else:
        print("未检测到匹配的 person，请检查视频是否包含 person 或调整匹配参数。")


if __name__ == '__main__':
    main()