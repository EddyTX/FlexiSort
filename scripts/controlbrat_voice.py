import cv2
import numpy as np
from picamera2 import Picamera2
import time
import cv2.aruco as aruco
import braccio_control_python as arm_controller

BOARD_WIDTH_REAL = 450
BOARD_HEIGHT_REAL = 250
SQUARE_UNIT_SIZE = 50
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

BOARD_CORNERS_PIXEL_TO_BOARD_COORDS = {
    1: np.array([0, 0], dtype=np.float32),
    2: np.array([BOARD_WIDTH_REAL, 0], dtype=np.float32),
    3: np.array([BOARD_WIDTH_REAL, BOARD_HEIGHT_REAL], dtype=np.float32),
    4: np.array([0, BOARD_HEIGHT_REAL], dtype=np.float32)
}

ARUCO_DICT = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
ARUCO_PARAMETERS = aruco.DetectorParameters()
EXPECTED_MARKER_IDS = [1, 2, 3, 4]

COLOR_RANGES = {
    'rosu': {'lower1': np.array([0, 100, 100]), 'upper1': np.array([10, 255, 255]),
             'lower2': np.array([170, 100, 100]), 'upper2': np.array([180, 255, 255])},
    'verde': {'lower': np.array([40, 40, 40]), 'upper': np.array([80, 255, 255])},
    'albastru': {'lower': np.array([100, 100, 100]), 'upper': np.array([130, 255, 255])},
    'galben': {'lower': np.array([20, 100, 100]), 'upper': np.array([30, 255, 255])},
}

picam2 = None
M_perspective_transform = None
transformed_output_width = 0
transformed_output_height = 0
pixels_per_real_unit_y_axis = 1.0
pixels_per_real_unit_x_axis = 1.0
is_arm_busy = False
last_display_frame_original = np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH, 3), dtype=np.uint8)
last_display_frame_warped = np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH, 3), dtype=np.uint8)


def calculate_perspective_transform_aruco(corners, ids):
    global pixels_per_real_unit_y_axis, pixels_per_real_unit_x_axis, transformed_output_width, transformed_output_height

    detected_ids = ids.flatten() if ids is not None else []
    if not all(id in detected_ids for id in EXPECTED_MARKER_IDS):
        return None

    try:
        src_points = np.float32([
            corners[np.where(ids == 1)[0][0]][0][0],
            corners[np.where(ids == 2)[0][0]][0][1],
            corners[np.where(ids == 3)[0][0]][0][2],
            corners[np.where(ids == 4)[0][0]][0][3] 
        ])
    except IndexError:
        print("Eroare: Nu toate ID-urile ArUco așteptate (1,2,3,4) au fost găsite.")
        return None

    width_id1_id2 = np.linalg.norm(src_points[0] - src_points[1])
    height_id1_id4 = np.linalg.norm(src_points[0] - src_points[3])

    pixels_per_real_unit_y_axis = width_id1_id2 / BOARD_WIDTH_REAL
    pixels_per_real_unit_x_axis = height_id1_id4 / BOARD_HEIGHT_REAL

    transformed_output_width = int(BOARD_WIDTH_REAL * pixels_per_real_unit_y_axis)
    transformed_output_height = int(BOARD_HEIGHT_REAL * pixels_per_real_unit_x_axis)

    dst_points = np.float32([
        [0, 0],
        [transformed_output_width - 1, 0],
        [transformed_output_width - 1, transformed_output_height - 1],
        [0, transformed_output_height - 1]
    ])

    M = cv2.getPerspectiveTransform(src_points, dst_points)
    return M

def convert_pixel_to_board_coords(pixel_x, pixel_y):
    if transformed_output_width == 0 or transformed_output_height == 0:
        return 0.0, 0.0

    board_y = (pixel_x / transformed_output_width) * BOARD_WIDTH_REAL
    board_x = (pixel_y / transformed_output_height) * BOARD_HEIGHT_REAL

    x_braccio = (250 + board_x) - 125
    y_braccio = 225 - board_y

    return y_braccio, x_braccio

def draw_grid_on_warped_image(img, square_size_mm, border_thickness=1, color=(100, 100, 100)):
    height, width, _ = img.shape
    step_x_pixels = int(square_size_mm * pixels_per_real_unit_x_axis)
    step_y_pixels = int(square_size_mm * pixels_per_real_unit_y_axis)

    if step_x_pixels <= 0: step_x_pixels = 1
    if step_y_pixels <= 0: step_y_pixels = 1

    for i in range(0, width, step_y_pixels):
        cv2.line(img, (i, 0), (i, height), color, border_thickness)

    for i in range(0, height, step_x_pixels):
        cv2.line(img, (0, i), (width, i), color, border_thickness)

def init_camera_and_vision():
    global picam2, transformed_output_width, transformed_output_height, last_display_frame_original, last_display_frame_warped
    
    picam2 = Picamera2()
    config = picam2.create_preview_configuration(
        main={"size": (CAMERA_WIDTH, CAMERA_HEIGHT), "format": "BGR888"},
        lores={"size": (CAMERA_WIDTH, CAMERA_HEIGHT), "format": "YUV420"}
    )
    picam2.configure(config)
    picam2.start()
    time.sleep(1) 
    
    last_display_frame_original = np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH, 3), dtype=np.uint8)
    last_display_frame_warped = np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH, 3), dtype=np.uint8)
    print("Camera și sistemul de viziune inițializate.")

def cleanup_camera_and_vision():
    global picam2
    if picam2:
        picam2.stop()
    cv2.destroyAllWindows()
    print("Camera și ferestrele CV2 închise.")


def perform_arm_action(x_target, y_target, pick_z, retract_z, sort_action=None):
    global is_arm_busy, picam2, last_display_frame_original, last_display_frame_warped, transformed_output_width, transformed_output_height
    is_arm_busy = True

    picam2.stop()
    print("Camera oprită.")

    warped_frame_height = transformed_output_height if transformed_output_height else CAMERA_HEIGHT
    warped_frame_width = transformed_output_width if transformed_output_width else CAMERA_WIDTH
    
    last_display_frame_original = np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH, 3), dtype=np.uint8)
    last_display_frame_warped = np.zeros((warped_frame_height, warped_frame_width, 3), dtype=np.uint8)

    message_original = "Braccio Ocupat... Camera Oprita!"
    message_warped = "Braccio Ocupat... Camera Oprita!"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    font_thickness = 2
    color = (0, 255, 255)

    cv2.putText(last_display_frame_original, message_original, (50, CAMERA_HEIGHT // 2), font, font_scale, color, font_thickness)
    cv2.putText(last_display_frame_warped, message_warped, (50, last_display_frame_warped.shape[0] // 2), font, font_scale, color, font_thickness)

    cv2.imshow("Original Frame", last_display_frame_original)
    cv2.imshow("Warped Frame", last_display_frame_warped)
    cv2.waitKey(1)

    try:
        print(f"Braccio se deplasează la obiectul la ({x_target:.1f}, {y_target:.1f})")

        arm_controller.home()
        time.sleep(2)

        arm_controller.go_to_coordinate(x_target, y_target, retract_z, "open")
        time.sleep(1.5)

        arm_controller.go_to_coordinate(x_target, y_target, pick_z, "open")
        time.sleep(1.5)

        arm_controller.go_to_coordinate(x_target, y_target, pick_z, "closed")
        time.sleep(1.5)

        arm_controller.go_to_coordinate(x_target, y_target, 150, "closed")
        time.sleep(1.5)

        arm_controller.go_to_coordinate(x_target, y_target, retract_z, "closed")
        time.sleep(1.5)

        final_x, final_y, final_z_drop = 200, 200, pick_z
        
        if sort_action == 'sortat_galben':
            final_x, final_y = 0, 200
        elif sort_action == 'sortat_rosu':
            final_x, final_y = 0, 300 
        elif sort_action == 'sortat_albastru':
            final_x, final_y = 0, 100
        elif sort_action == 'release':
            print("Eliberează obiectul la poziția curentă.")
            pass 
        else:
            print("Avertisment: Acțiune de sortare/eliberare necunoscută. Revenire la home.")
            arm_controller.home()
            is_arm_busy = False
            picam2.start()
            time.sleep(1)
            return

        arm_controller.go_to_coordinate(final_x, final_y, retract_z, "closed")
        time.sleep(1.5)

        arm_controller.go_to_coordinate(final_x, final_y, final_z_drop, "closed")
        time.sleep(1.5)

        arm_controller.open_gripper()
        time.sleep(1.5)

        arm_controller.go_to_coordinate(final_x, final_y, retract_z, "open")
        time.sleep(1.5)

        arm_controller.home()
        print(f"Acțiune finalizată: obiect {sort_action.split('_')[1] if sort_action and 'sortat' in sort_action else 'necunoscut'} ridicat și mutat/eliberat!")

    except Exception as e:
        print(f"Eroare la controlul brațului: {e}")
        try:
            arm_controller.home()
        except Exception as home_e:
            print(f"Eroare la revenirea în poziția home după eroare: {home_e}")
    finally:
        picam2.start()
        print("Camera repornită.")
        time.sleep(1)
        is_arm_busy = False

def process_vision_frame(target_color=None):
    global M_perspective_transform, transformed_output_width, transformed_output_height, \
           last_display_frame_original, last_display_frame_warped, is_arm_busy, \
           pixels_per_real_unit_x_axis, pixels_per_real_unit_y_axis

    if is_arm_busy or picam2 is None:
        cv2.imshow("Original Frame", last_display_frame_original)
        cv2.imshow("Warped Frame", last_display_frame_warped)
        cv2.waitKey(1)
        return False

    frame = picam2.capture_array()
    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    display_frame_original = frame_bgr.copy()
    display_frame_warped = np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH, 3), dtype=np.uint8)

    corners, ids, rejected = aruco.detectMarkers(frame_bgr, ARUCO_DICT, parameters=ARUCO_PARAMETERS)

    if ids is not None:
        aruco.drawDetectedMarkers(display_frame_original, corners, ids)

    if ids is not None and len(ids) == len(EXPECTED_MARKER_IDS):
        M_perspective_transform = calculate_perspective_transform_aruco(corners, ids)

        if M_perspective_transform is not None:
            display_frame_warped = cv2.warpPerspective(frame_bgr, M_perspective_transform, (transformed_output_width, transformed_output_height))

            try:
                src_points_debug = np.float32([
                    corners[np.where(ids == 1)[0][0]][0][0],
                    corners[np.where(ids == 2)[0][0]][0][1],
                    corners[np.where(ids == 3)[0][0]][0][2],
                    corners[np.where(ids == 4)[0][0]][0][3]
                ])
                for i, (x, y) in enumerate(src_points_debug):
                    cv2.circle(display_frame_original, (int(x), int(y)), 8, (0, 255, 255), -1)
                    cv2.putText(display_frame_original, str(i), (int(x) + 10, int(y) + 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.polylines(display_frame_original, [np.int32(src_points_debug)], True, (0, 255, 0), 2)
            except Exception as e:
                pass

            draw_grid_on_warped_image(display_frame_warped, SQUARE_UNIT_SIZE)

            hsv_warped_frame = cv2.cvtColor(display_frame_warped, cv2.COLOR_BGR2HSV)
            
            object_found_and_action_taken = False
            
            colors_to_check = [target_color] if target_color else list(COLOR_RANGES.keys())

            for color_name in colors_to_check:
                if color_name not in COLOR_RANGES:
                    continue

                hsv_config = COLOR_RANGES[color_name]
                mask = None
                if color_name == 'rosu':
                    mask1 = cv2.inRange(hsv_warped_frame, hsv_config['lower1'], hsv_config['upper1'])
                    mask2 = cv2.inRange(hsv_warped_frame, hsv_config['lower2'], hsv_config['upper2'])
                    mask = cv2.bitwise_or(mask1, mask2)
                else:
                    mask = cv2.inRange(hsv_warped_frame, hsv_config['lower'], hsv_config['upper'])
                
                kernel = np.ones((5, 5), np.uint8)
                mask = cv2.erode(mask, kernel, iterations=1)
                mask = cv2.dilate(mask, kernel, iterations=2)

                contours, _ = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                for contour in contours:
                    area = cv2.contourArea(contour)

                    if 500 < area < 50000:
                        M_contour = cv2.moments(contour)
                        if M_contour["m00"] != 0:
                            cX = int(M_contour["m10"] / M_contour["m00"])
                            cY = int(M_contour["m01"] / M_contour["m00"])

                            cv2.circle(display_frame_warped, (cX, cY), 7, (0, 255, 0), -1)
                            cv2.drawContours(display_frame_warped, [contour], -1, (0, 0, 255), 2)

                            board_y, board_x = convert_pixel_to_board_coords(cX, cY)

                            text = f"{color_name}: Y={board_y:.1f}, X={board_x:.1f}"
                            cv2.putText(display_frame_warped, text, (cX - 60, cY - 20),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                            print(f"Detectat: {color_name} la Coordonate (Y, X): ({board_y:.1f}, {board_x:.1f})")

                            PICK_UP_Z = 60
                            RETRACT_Z = 120

                            x_braccio_target = board_x
                            y_braccio_target = board_y

                            print(f"Trimite brațului la Coordonate Braccio (X, Y, Z): ({x_braccio_target:.1f}, {y_braccio_target:.1f}, {PICK_UP_Z:.1f})")

                            sort_action_key = f"sortat_{color_name}"
                            perform_arm_action(x_braccio_target, y_braccio_target, PICK_UP_Z, RETRACT_Z, sort_action_key)

                            object_found_and_action_taken = True
                            break
                if object_found_and_action_taken:
                    break
        else:
            cv2.putText(display_frame_warped, "Astept comanda vocala...", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    else:
        cv2.putText(display_frame_original, "Astept markeri ArUco (1,2,3,4)...", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    
    last_display_frame_original = display_frame_original.copy()
    last_display_frame_warped = display_frame_warped.copy()
    
    cv2.imshow("Original Frame", last_display_frame_original)
    cv2.imshow("Warped Frame", last_display_frame_warped)

    return object_found_and_action_taken