import cv2
import numpy as np
from picamera2 import Picamera2
import time
import cv2.aruco as aruco
from collections import Counter
import mediapipe as mp
import threading
import queue 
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

M_perspective_transform = None
transformed_output_width = 0
transformed_output_height = 0
current_target_object = None
mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands
hands_detector = mp_hands.Hands(static_image_mode=False, min_detection_confidence=0.7, min_tracking_confidence=0.7, max_num_hands=1)

TIP_IDS = [8, 12, 16, 20]
THUMB_TIP_ID = 4
THUMB_MCP_ID = 2

gesture_detected_time = None
last_fingers_up_count = -1
arm_command_queue = queue.Queue()
current_six_coords_index = 0 

def find_hand_landmarks(image, hands_model):
    """Detectează reperele mâinii și le desenează pe imagine."""
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands_model.process(image_rgb)
    
    lm_list = []
    if results.multi_hand_landmarks:

        hand_landmarks = results.multi_hand_landmarks[0] 
        mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
        
        h, w, _ = image.shape
        for id, lm in enumerate(hand_landmarks.landmark):
            cx, cy = int(lm.x * w), int(lm.y * h)
            lm_list.append([id, cx, cy])
    return results, lm_list

def count_fingers_up(lm_list):
    """Numără degetele ridicate."""
    fingers = []
    
    if len(lm_list) > 0:

        if lm_list[THUMB_TIP_ID][1] > lm_list[THUMB_MCP_ID][1]: 
             fingers.append(1) 
        else:
             fingers.append(0)
        for id in TIP_IDS: 
            if lm_list[id][2] < lm_list[id-2][2]: 
                fingers.append(1)
            else:
                fingers.append(0)
    else:
        fingers = [0, 0, 0, 0, 0] 

    up_count = Counter(fingers)[1]
    return up_count, None 

def calculate_perspective_transform_aruco(corners, ids):
    """Calculează și returnează matricea de transformare de perspectivă."""
    detected_ids = ids.flatten() if ids is not None else []
    if not all(id in detected_ids for id in EXPECTED_MARKER_IDS):
        return None, None, None
    try:
        src_points = np.float32([
            corners[np.where(ids == 1)[0][0]][0][0], 
            corners[np.where(ids == 2)[0][0]][0][1], 
            corners[np.where(ids == 3)[0][0]][0][2], 
            corners[np.where(ids == 4)[0][0]][0][3]  
        ])
    except IndexError:
        print("Eroare: Nu toate ID-urile ArUco așteptate (1,2,3,4) au fost găsite sau ordinea colțurilor este incorectă.")
        return None, None, None

    output_width_pixels = BOARD_WIDTH_REAL
    output_height_pixels = BOARD_HEIGHT_REAL

    dst_points = np.float32([
        [0, 0],
        [output_width_pixels - 1, 0],
        [output_width_pixels - 1, output_height_pixels - 1],
        [0, output_height_pixels - 1]
    ])

    M = cv2.getPerspectiveTransform(src_points, dst_points)
    return M, output_width_pixels, output_height_pixels

def convert_pixel_to_board_coords(pixel_x, pixel_y):
    """Convertește coordonatele pixelilor din imaginea deformată în coordonate Braccio."""
    if transformed_output_width == 0 or transformed_output_height == 0:
        return 0.0, 0.0

    normalized_x_pixel = pixel_x / transformed_output_width
    normalized_y_pixel = pixel_y / transformed_output_height

    mapped_board_x_real = normalized_y_pixel * BOARD_HEIGHT_REAL
    mapped_board_y_real = normalized_x_pixel * BOARD_WIDTH_REAL

    braccio_x = (250 + mapped_board_x_real) - 125 
    braccio_y = 225 - mapped_board_y_real       

    return braccio_x, braccio_y

def draw_grid_on_warped_image(img, square_size_mm, border_thickness=1, color=(100, 100, 100)):
    """Desenează o grilă pe imaginea deformată pentru vizualizare."""
    height, width, _ = img.shape
    
    step_x_pixels = int(square_size_mm * (height / BOARD_HEIGHT_REAL)) 
    step_y_pixels = int(square_size_mm * (width / BOARD_WIDTH_REAL)) 

    for i in range(0, width, step_y_pixels):
        cv2.line(img, (i, 0), (i, height), color, border_thickness)

    for i in range(0, height, step_x_pixels):
        cv2.line(img, (0, i), (width, i), color, border_thickness)


def get_sort_coords_rosu():
    return (0, 300)

def get_sort_coords_galben():
    return (0, 200)

def get_sort_coords_albastru():
    return (0, 100)

class BraccioControlThread(threading.Thread):
    def __init__(self, command_queue):
        super().__init__()
        self.command_queue = command_queue
        self.running = True
        self.arm_busy_event = threading.Event() 

    def run(self):
        global current_target_object 
        print("Braccio Control Thread: Început.")
        arm_controller.home() 
        time.sleep(2)
        print("Braccio Control Thread: Brațul este home.")
        self.arm_busy_event.clear() 

        while self.running:
            try:
                command = self.command_queue.get(timeout=1) 
                self.arm_busy_event.set() 
                print(f"Braccio Control Thread: Primită comandă: {command}")

                action_type = command['action']

                if action_type == 'sort_color': 
                    target_x = command['x']
                    target_y = command['y']
                    sort_coords_func = command['sort_coords_func']
                    color_name = command['color_name']

                    print(f"Braccio: Mă deplasez pentru a sorta obiectul {color_name}.")
                    print(f"Braccio se deplasează la ({target_x:.1f}, {target_y:.1f}) pentru obiectul {color_name}")

                    arm_controller.go_to_coordinate(target_x, target_y, 100, "open") 
                    time.sleep(1.5)

                    arm_controller.go_to_coordinate(target_x, target_y, 50, "open") 
                    time.sleep(1.5)

                    arm_controller.go_to_coordinate(target_x, target_y, 50, "closed") 
                    time.sleep(1.5)

                    arm_controller.go_to_coordinate(target_x, target_y, 150, "closed") 
                    time.sleep(1.5)
                    
                    sort_x, sort_y = sort_coords_func()
                    arm_controller.go_to_coordinate(sort_x, sort_y, 120, "closed") 
                    time.sleep(1.5)

                    arm_controller.go_to_coordinate(sort_x, sort_y, 80, "closed") 
                    time.sleep(1.5)

                    arm_controller.open_gripper() 
                    time.sleep(1)

                    arm_controller.go_to_coordinate(sort_x, sort_y, 100, "open") 
                    time.sleep(1.5)
                    
                    arm_controller.home() 
                    print(f"Braccio Control Thread: Acțiune finalizată: obiect {color_name} sortat!")
                    current_target_object = None 
                
                elif action_type == 'fixed_sequence_4_fingers':
                    print("Braccio: Execut secvența fixă pentru 4 degete.")
                    
                    arm_controller.go_to_coordinate(0, 200, 150)
                    arm_controller.open_gripper()
                    time.sleep(5.0)
                    arm_controller.close_gripper()
                    time.sleep(1.5)

                    arm_controller.go_to_coordinate(300, 170, 150, "closed")
                    time.sleep(1.5)
                    
                    arm_controller.go_to_coordinate(300, 170, 70, "closed")
                    time.sleep(1.5)

                    arm_controller.go_to_coordinate(300, 50, 70, "closed")
                    time.sleep(1.5)

                    arm_controller.go_to_coordinate(200, 50, 70, "closed") 
                    time.sleep(1.5)

                    arm_controller.go_to_coordinate(200, -50, 70, "closed") 
                    time.sleep(1.5)

                    arm_controller.go_to_coordinate(300, -50, 70, "closed") 
                    time.sleep(1.5)

                    arm_controller.go_to_coordinate(300, -170, 70, "closed") 
                    time.sleep(1.5)

                    arm_controller.go_to_coordinate(300, -170, 150, "closed") 
                    time.sleep(1.5)

                    arm_controller.open_gripper()
                    time.sleep(1)
                    
                    arm_controller.home() 
                    print("Braccio Control Thread: Secvența fixă pentru 4 degete a fost executată!")
                    current_target_object = None 
                
                elif action_type == 'home':
                    arm_controller.home()
                    print("Braccio Control Thread: Brațul este home.")
                self.command_queue.task_done() 
                self.arm_busy_event.clear() 

            except queue.Empty:
                pass
            except Exception as e:
                print(f"Eroare în Braccio Control Thread: {e}")
                self.arm_busy_event.clear() 

    def stop(self):
        self.running = False
        print("Braccio Control Thread: Oprit.")

picam2 = Picamera2()
config = picam2.create_preview_configuration(
    main={"size": (CAMERA_WIDTH, CAMERA_HEIGHT), "format": "BGR888"},
    lores={"size": (CAMERA_WIDTH, CAMERA_HEIGHT), "format": "YUV420"}
)
picam2.configure(config)
picam2.start()

time.sleep(1)

braccio_thread = BraccioControlThread(arm_command_queue)
braccio_thread.start()

try:
    while True:
        frame = picam2.capture_array()
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        display_frame_original = frame_bgr.copy()
        
        results_hands, lm_list = find_hand_landmarks(display_frame_original, hands_detector)
        fingers_up_count, _ = count_fingers_up(lm_list)
        
        cv2.putText(display_frame_original, f"Degete sus: {fingers_up_count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        display_frame_warped = np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH, 3), dtype=np.uint8)

        corners, ids, rejected = aruco.detectMarkers(frame_bgr, ARUCO_DICT, parameters=ARUCO_PARAMETERS)

        if ids is not None:
            aruco.drawDetectedMarkers(display_frame_original, corners, ids)

        if ids is not None and len(ids) == len(EXPECTED_MARKER_IDS):
            M_perspective_transform, new_width, new_height = \
                calculate_perspective_transform_aruco(corners, ids)

            if M_perspective_transform is not None:
                transformed_output_width = new_width
                transformed_output_height = new_height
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
                    cv2.polylines(display_frame_original, [np.int32(src_points_debug)], True, (0, 255, 0), 2)
                except Exception as e:
                    print(f"Eroare la desenarea punctelor ArUco: {e}")

                draw_grid_on_warped_image(display_frame_warped, SQUARE_UNIT_SIZE)

                hsv_warped_frame = cv2.cvtColor(display_frame_warped, cv2.COLOR_BGR2HSV)
                
                detected_objects = [] 

                for color_name, hsv_config in COLOR_RANGES.items():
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

                                x_braccio, y_braccio = convert_pixel_to_board_coords(cX, cY)

                                detected_objects.append({
                                    'color': color_name,
                                    'center_x_pixel': cX,
                                    'center_y_pixel': cY,
                                    'contour': contour,
                                    'braccio_x': x_braccio,
                                    'braccio_y': y_braccio
                                })

                                cv2.circle(display_frame_warped, (cX, cY), 7, (0, 255, 0), -1)
                                cv2.drawContours(display_frame_warped, [contour], -1, (0, 0, 255), 2)
                                text = f"{color_name}" 
                                cv2.putText(display_frame_warped, text, (cX - 40, cY - 20),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                if detected_objects:
                    detected_objects.sort(key=lambda obj: obj['center_x_pixel'])

                    for i, obj in enumerate(detected_objects):
                        obj_idx = i + 1 
                        cv2.putText(display_frame_warped, f"({obj_idx})", (obj['center_x_pixel'] + 10, obj['center_y_pixel'] + 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2) 
                
                if not braccio_thread.arm_busy_event.is_set(): 
                    if 1 <= fingers_up_count <= 3 and detected_objects:
                        selected_object_index = fingers_up_count - 1 
                        if 0 <= selected_object_index < len(detected_objects):
                            object_to_sort = detected_objects[selected_object_index]
                            
                            cv2.drawContours(display_frame_warped, [object_to_sort['contour']], -1, (255, 0, 255), 3) 
                            cv2.putText(display_frame_warped, "ALES!", (object_to_sort['center_x_pixel'] - 30, object_to_sort['center_y_pixel'] + 30),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)

                            sort_coords_func = None
                            if object_to_sort['color'] == 'rosu':
                                sort_coords_func = get_sort_coords_rosu
                            elif object_to_sort['color'] == 'galben':
                                sort_coords_func = get_sort_coords_galben
                            elif object_to_sort['color'] == 'albastru':
                                sort_coords_func = get_sort_coords_albastru
                            
                            if sort_coords_func:
                                if gesture_detected_time is None or last_fingers_up_count != fingers_up_count:
                                    gesture_detected_time = time.time()
                                    last_fingers_up_count = fingers_up_count
                                    print(f"Obiectul numarul {fingers_up_count}, de culoare {object_to_sort['color']} ales. Aștept 2 secunde pentru confirmare.")
                                    
                                time_remaining = 2 - (time.time() - gesture_detected_time)
                                if time_remaining > 0:
                                    cv2.putText(display_frame_original, f"Sortare in {int(time_remaining)+1}s...", (10, 110),
                                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                                
                                if gesture_detected_time is not None and (time.time() - gesture_detected_time) >= 2 and not braccio_thread.arm_busy_event.is_set():
                                    print(f"Delay de 2 secunde trecut. Trimite comandă de sortare pentru {object_to_sort['color']}.")
                                    
                                    arm_command_queue.put({
                                        'action': 'sort_color', 
                                        'x': object_to_sort['braccio_x'],
                                        'y': object_to_sort['braccio_y'],
                                        'sort_coords_func': sort_coords_func,
                                        'color_name': object_to_sort['color']
                                    })
                                    current_target_object = {
                                        'color': object_to_sort['color'],
                                        'braccio_x': object_to_sort['braccio_x'],
                                        'braccio_y': object_to_sort['braccio_y']
                                    }
                                    
                                    gesture_detected_time = None
                                    last_fingers_up_count = -1 
                            else:
                                cv2.putText(display_frame_original, "Culoare necunoscuta pentru sortare!", (10, 110),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                                gesture_detected_time = None
                        else:
                            cv2.putText(display_frame_original, "Obiect selectat invalid!", (10, 110),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                            gesture_detected_time = None
                            last_fingers_up_count = -1

                    elif fingers_up_count == 4:
                        if gesture_detected_time is None or last_fingers_up_count != fingers_up_count:
                            gesture_detected_time = time.time()
                            last_fingers_up_count = fingers_up_count
                            print(f"Detectat 4 degete. Voi executa o secvență fixă. Aștept 2 secunde pentru confirmare.")
                        
                        time_remaining = 2 - (time.time() - gesture_detected_time)
                        if time_remaining > 0:
                            cv2.putText(display_frame_original, f"Executare secventa in {int(time_remaining)+1}s...", (10, 110),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                        
                        if gesture_detected_time is not None and (time.time() - gesture_detected_time) >= 2 and not braccio_thread.arm_busy_event.is_set():
                            print(f"Delay de 2 secunde trecut. Trimite comandă pentru secvența fixă.")
                            
                            arm_command_queue.put({
                                'action': 'fixed_sequence_4_fingers'
                            })
                            current_target_object = None
                            
                            gesture_detected_time = None
                            last_fingers_up_count = -1 

                    else:
                        gesture_detected_time = None
                        if last_fingers_up_count != fingers_up_count: 
                            last_fingers_up_count = fingers_up_count

                else:
                    gesture_detected_time = None 
                    last_fingers_up_count = -1 
            
            else:
                cv2.putText(display_frame_original, "Astept markeri ArUco vizibili si ordonati corect!", (50, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                gesture_detected_time = None 
                last_fingers_up_count = -1 
        else:
            cv2.putText(display_frame_original, "Astept markeri ArUco (1,2,3,4)...", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            gesture_detected_time = None 
            last_fingers_up_count = -1 

        arm_status = "Ocupat" if braccio_thread.arm_busy_event.is_set() else "Liber"
        cv2.putText(display_frame_original, f"Braccio: {arm_status}", (CAMERA_WIDTH - 200, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255) if arm_status == "Ocupat" else (0, 255, 0), 2)

        if current_target_object and braccio_thread.arm_busy_event.is_set():
            cv2.putText(display_frame_original, f"Tinta: {current_target_object['color']} ({current_target_object['braccio_x']:.1f}, {current_target_object['braccio_y']:.1f})", 
                        (CAMERA_WIDTH - 350, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

        cv2.imshow("Original Frame", display_frame_original)
        cv2.imshow("Warped Frame", display_frame_warped)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    braccio_thread.stop() 
    braccio_thread.join() 
    picam2.stop()
    cv2.destroyAllWindows()
    print("Program oprit.")