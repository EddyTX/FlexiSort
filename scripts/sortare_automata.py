import cv2
import numpy as np
from picamera2 import Picamera2
import time
import cv2.aruco as aruco

# Importă funcțiile din scriptul de control al brațului
import braccio_control_python as arm_controller

# --- Configurații plansa și cameră ---
BOARD_WIDTH_REAL = 450
BOARD_HEIGHT_REAL = 250
SQUARE_UNIT_SIZE = 50
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# --- Coordonatele Reale ale Colțurilor Planșei ---
BOARD_CORNERS_PIXEL_TO_BOARD_COORDS = {
    1: np.array([0, 0], dtype=np.float32),
    2: np.array([BOARD_WIDTH_REAL, 0], dtype=np.float32),
    3: np.array([BOARD_WIDTH_REAL, BOARD_HEIGHT_REAL], dtype=np.float32),
    4: np.array([0, BOARD_HEIGHT_REAL], dtype=np.float32) # Corectat pentru Bottom-Left
}

# --- Configurații ArUco ---
ARUCO_DICT = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
ARUCO_PARAMETERS = aruco.DetectorParameters()
EXPECTED_MARKER_IDS = [1, 2, 3, 4]

# --- Intervalele HSV pentru culori (ACESTEA TREBUIE CALIBRATE!) ---
# PENTRU CULOAREA ROSU: Asigură-te că folosești două intervale pentru roșu,
# deoarece roșu este la capetele spectrului HSV (0-10 și 170-180).
# Dacă obiectele tale roșii sunt în general de o nuanță specifică,
# poți începe cu un singur interval și îl ajustezi.
# Aici am adăugat un al doilea interval comun pentru roșu.
COLOR_RANGES = {
    'rosu': {'lower1': np.array([0, 100, 100]), 'upper1': np.array([10, 255, 255]),
             'lower2': np.array([170, 100, 100]), 'upper2': np.array([180, 255, 255])},
    'verde': {'lower': np.array([40, 40, 40]), 'upper': np.array([80, 255, 255])},
    'albastru': {'lower': np.array([100, 100, 100]), 'upper': np.array([130, 255, 255])},
    'galben': {'lower': np.array([20, 100, 100]), 'upper': np.array([30, 255, 255])},
}

# --- Variabile Globale pentru Transformare ---
M_perspective_transform = None
transformed_output_width = 0
transformed_output_height = 0

pixels_per_real_unit_y_axis = 1.0
pixels_per_real_unit_x_axis = 1.0

# --- Variabilă de stare pentru braț ---
is_arm_busy = False

# --- Variabile globale pentru cadrele afișate ---
last_display_frame_original = np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH, 3), dtype=np.uint8)
last_display_frame_warped = np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH, 3), dtype=np.uint8)


# --- Coordonate de Drop-off pentru Sortare (X, Y, Z în mm) ---
# Acestea sunt acum configurate conform cerințelor tale.
# Asigură-te că aceste coordonate sunt accesibile fizic pentru brațul tău!
DROP_OFF_COORDINATES = {
    'rosu': {'x': 0, 'y': 300, 'z': 80},   # Noua locație pentru roșu
    'galben': {'x': 0, 'y': 200, 'z': 80},  # Noua locație pentru galben
    'albastru': {'x': 0, 'y': 100, 'z': 80},    # Noua locație pentru albastru
    'retract_z': 120 # O înălțime de retragere după drop
}


# --- Funcții pentru transformarea coordonatelor ---
def calculate_perspective_transform_aruco(corners, ids):
    global pixels_per_real_unit_y_axis, pixels_per_real_unit_x_axis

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
        print("Eroare: Nu toate ID-urile ArUco așteptate (1,2,3,4) au fost găsite.")
        return None, None, None

    output_width_pixels = int(BOARD_WIDTH_REAL * pixels_per_real_unit_y_axis)
    output_height_pixels = int(BOARD_HEIGHT_REAL * pixels_per_real_unit_x_axis)

    dst_points = np.float32([
        [0, 0],
        [output_width_pixels - 1, 0],
        [output_width_pixels - 1, output_height_pixels - 1],
        [0, output_height_pixels - 1]
    ])

    M = cv2.getPerspectiveTransform(src_points, dst_points)
    return M, output_width_pixels, output_height_pixels

def convert_pixel_to_board_coords(pixel_x, pixel_y):
    if transformed_output_width == 0 or transformed_output_height == 0:
        return 0.0, 0.0

    board_y = (pixel_x / transformed_output_width) * BOARD_WIDTH_REAL
    board_x = (pixel_y / transformed_output_height) * BOARD_HEIGHT_REAL

    x = (250 + board_x) - 125
    y = 225 - board_y

    return y, x

def draw_grid_on_warped_image(img, square_size_mm, border_thickness=1, color=(100, 100, 100)):
    height, width, _ = img.shape
    step_x_pixels = int(square_size_mm * pixels_per_real_unit_x_axis)
    step_y_pixels = int(square_size_mm * pixels_per_real_unit_y_axis)

    for i in range(0, width, step_y_pixels):
        cv2.line(img, (i, 0), (i, height), color, border_thickness)

    for i in range(0, height, step_x_pixels):
        cv2.line(img, (0, i), (width, i), color, border_thickness)

# --- Funcții Noi pentru Sortare (pe baza de coordonate X, Y, Z) ---

def sortat_galben():
    """Mută obiectul la locația de sortare pentru galben și îl eliberează."""
    print(f"Sortare obiect galben la X:{DROP_OFF_COORDINATES['galben']['x']}, Y:{DROP_OFF_COORDINATES['galben']['y']}, Z:{DROP_OFF_COORDINATES['galben']['z']}")
    arm_controller.go_to_coordinate(
        DROP_OFF_COORDINATES['galben']['x'],
        DROP_OFF_COORDINATES['galben']['y'],
        DROP_OFF_COORDINATES['galben']['z'],
        "closed" # Brațul este închis cu obiectul
    )
    time.sleep(1.5)
    arm_controller.open_gripper() # Deschide gripper-ul pentru a elibera obiectul
    time.sleep(1.5)
    arm_controller.go_to_coordinate(
        DROP_OFF_COORDINATES['galben']['x'],
        DROP_OFF_COORDINATES['galben']['y'],
        DROP_OFF_COORDINATES['retract_z'], # Retragere ușoară după drop
        "open" # Păstrează gripper-ul deschis
    )
    time.sleep(1.5)

def sortat_rosu():
    """Mută obiectul la locația de sortare pentru roșu și îl eliberează."""
    print(f"Sortare obiect roșu la X:{DROP_OFF_COORDINATES['rosu']['x']}, Y:{DROP_OFF_COORDINATES['rosu']['y']}, Z:{DROP_OFF_COORDINATES['rosu']['z']}")
    arm_controller.go_to_coordinate(
        DROP_OFF_COORDINATES['rosu']['x'],
        DROP_OFF_COORDINATES['rosu']['y'],
        DROP_OFF_COORDINATES['rosu']['z'],
        "closed"
    )
    time.sleep(1.5)
    arm_controller.open_gripper()
    time.sleep(1.5)
    arm_controller.go_to_coordinate(
        DROP_OFF_COORDINATES['rosu']['x'],
        DROP_OFF_COORDINATES['rosu']['y'],
        DROP_OFF_COORDINATES['retract_z'], # Retragere ușoară după drop
        "open"
    )
    time.sleep(1.5)

def sortat_albastru():
    """Mută obiectul la locația de sortare pentru albastru și îl eliberează."""
    print(f"Sortare obiect albastru la X:{DROP_OFF_COORDINATES['albastru']['x']}, Y:{DROP_OFF_COORDINATES['albastru']['y']}, Z:{DROP_OFF_COORDINATES['albastru']['z']}")
    arm_controller.go_to_coordinate(
        DROP_OFF_COORDINATES['albastru']['x'],
        DROP_OFF_COORDINATES['albastru']['y'],
        DROP_OFF_COORDINATES['albastru']['z'],
        "closed"
    )
    time.sleep(1.5)
    arm_controller.open_gripper()
    time.sleep(1.5)
    arm_controller.go_to_coordinate(
        DROP_OFF_COORDINATES['albastru']['x'],
        DROP_OFF_COORDINATES['albastru']['y'],
        DROP_OFF_COORDINATES['retract_z'], # Retragere ușoară după drop
        "open"
    )
    time.sleep(1.5)


# --- FUNCȚIE PENTRU CONTROLUL BRAȚULUI CU OPRIREA CAMEREI (modificată) ---
# Acum primește și 'sort_action' pentru a ști unde să ducă obiectul
def perform_arm_action(x_target, y_target, pick_z, retract_z, sort_action=None):
    global is_arm_busy
    is_arm_busy = True # Setează flag-ul imediat ce începe acțiunea

    # Oprește camera înainte de a începe mișcările brațului
    picam2.stop()
    print("Camera oprită.")

    # Creează un ecran negru cu un mesaj pentru a indica că brațul este ocupat
    global last_display_frame_original, last_display_frame_warped
    last_display_frame_original = np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH, 3), dtype=np.uint8)
    # Ensure transformed_output_height/width are not zero for warped frame initialization
    warped_frame_height = transformed_output_height if transformed_output_height else CAMERA_HEIGHT
    warped_frame_width = transformed_output_width if transformed_output_width else CAMERA_WIDTH
    last_display_frame_warped = np.zeros((warped_frame_height, warped_frame_width, 3), dtype=np.uint8)

    message_original = "Braccio Ocupat... Camera Oprita!"
    message_warped = "Braccio Ocupat... Camera Oprita!"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    font_thickness = 2
    color = (0, 255, 255) # Galben

    # Adaugă mesajul la cadrele "înghețate"
    cv2.putText(last_display_frame_original, message_original, (50, CAMERA_HEIGHT // 2), font, font_scale, color, font_thickness)
    cv2.putText(last_display_frame_warped, message_warped, (50, last_display_frame_warped.shape[0] // 2), font, font_scale, color, font_thickness)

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

        

        # Acum obiectul este ridicat și ne deplasăm către zona de sortare specifică culorii
        if sort_action == 'sortat_galben':
            sortat_galben() # Apelăm funcția locală pentru galben
        elif sort_action == 'sortat_rosu':
            sortat_rosu()   # Apelăm funcția locală pentru roșu
        elif sort_action == 'sortat_albastru':
            sortat_albastru() # Apelăm funcția locală pentru albastru
        else:
            print("Avertisment: Acțiune de sortare necunoscută. Revenire la home.")
            arm_controller.home() # Fallback

        arm_controller.home() # Întotdeauna revenim la poziția home
        print(f"Acțiune finalizată: obiect {sort_action.split('_')[1] if sort_action else 'necunoscut'} ridicat și mutat!")

    except Exception as e:
        print(f"Eroare la controlul brațului: {e}")
        try:
            arm_controller.home()
        except Exception as home_e:
            print(f"Eroare la revenirea în poziția home după eroare: {home_e}")
    finally:
        # Repornește camera după ce acțiunea brațului s-a terminat (sau a eșuat)
        picam2.start()
        print("Camera repornită.")
        time.sleep(1) # Dă-i camerei un moment să se stabilizeze
        is_arm_busy = False # Resetează flag-ul


# --- Inițializare camera ---
picam2 = Picamera2()
config = picam2.create_preview_configuration(
    main={"size": (CAMERA_WIDTH, CAMERA_HEIGHT), "format": "BGR888"},
    lores={"size": (CAMERA_WIDTH, CAMERA_HEIGHT), "format": "YUV420"}
)
picam2.configure(config)
picam2.start()

# Dă-i camerei un moment să pornească
time.sleep(1)

# --- Bucla Principală ---
try:
    while True:
        if not is_arm_busy:
            # Capturează un cadru doar dacă brațul nu este ocupat
            frame = picam2.capture_array()
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

            display_frame_original = frame_bgr.copy()
            display_frame_warped = np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH, 3), dtype=np.uint8) # Default la imagine goală

            # Detectează markerii ArUco
            corners, ids, rejected = aruco.detectMarkers(frame_bgr, ARUCO_DICT, parameters=ARUCO_PARAMETERS)

            if ids is not None:
                aruco.drawDetectedMarkers(display_frame_original, corners, ids)

            # Calculează și aplică transformarea de perspectivă
            if ids is not None and len(ids) == len(EXPECTED_MARKER_IDS):
                M_perspective_transform, new_width, new_height = \
                    calculate_perspective_transform_aruco(corners, ids)

                if M_perspective_transform is not None:
                    transformed_output_width = new_width
                    transformed_output_height = new_height
                    display_frame_warped = cv2.warpPerspective(frame_bgr, M_perspective_transform, (transformed_output_width, transformed_output_height))

                    # --- DEBUG: Desenează punctele sursă folosite pe frame-ul original ---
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
                    
                    object_detected_and_handled = False
                    
                    # Iterăm prin culori pentru detecție
                    for color_name, hsv_config in COLOR_RANGES.items():
                        if object_detected_and_handled:
                            break # Oprește căutarea de alte culori dacă un obiect a fost deja gestionat

                        mask = None
                        if color_name == 'rosu':
                            # Combină măștile pentru ambele intervale de roșu
                            mask1 = cv2.inRange(hsv_warped_frame, hsv_config['lower1'], hsv_config['upper1'])
                            mask2 = cv2.inRange(hsv_warped_frame, hsv_config['lower2'], hsv_config['upper2'])
                            mask = cv2.bitwise_or(mask1, mask2)
                        else:
                            mask = cv2.inRange(hsv_warped_frame, hsv_config['lower'], hsv_config['upper'])
                        
                        # Operații morfologice
                        kernel = np.ones((5, 5), np.uint8)
                        mask = cv2.erode(mask, kernel, iterations=1)
                        mask = cv2.dilate(mask, kernel, iterations=2)

                        contours, _ = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                        for contour in contours:
                            area = cv2.contourArea(contour)

                            if 500 < area < 50000: # Ajustează aceste valori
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

                                    # Salvează cadrele curente înainte de a apela funcția blocantă
                                    last_display_frame_original = display_frame_original.copy()
                                    last_display_frame_warped = display_frame_warped.copy()

                                    # Alege acțiunea de sortare în funcție de culoare
                                    if color_name == 'galben':
                                        perform_arm_action(x_braccio_target, y_braccio_target, PICK_UP_Z, RETRACT_Z, 'sortat_galben')
                                    elif color_name == 'rosu':
                                        perform_arm_action(x_braccio_target, y_braccio_target, PICK_UP_Z, RETRACT_Z, 'sortat_rosu')
                                    elif color_name == 'albastru':
                                        perform_arm_action(x_braccio_target, y_braccio_target, PICK_UP_Z, RETRACT_Z, 'sortat_albastru')
                                    # Poți adăuga alte culori și acțiuni aici

                                    object_detected_and_handled = True
                                    break # Ieși din bucla 'for contour' după ce ai găsit și acționat pe un obiect
                        if object_detected_and_handled:
                            break # Ieși din bucla 'for color_name' dacă un obiect a fost gestionat
                else:
                    cv2.putText(display_frame_original, "Aștept markeri ArUco vizibili și ordonați corect!", (50, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            else:
                cv2.putText(display_frame_original, "Aștept markeri ArUco (1,2,3,4)...", (50, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            # Actualizează cadrele salvate doar când camera este activă
            last_display_frame_original = display_frame_original.copy()
            last_display_frame_warped = display_frame_warped.copy()
        
        # Afișează întotdeauna cele mai recente cadre (fie live, fie cele salvate/cu mesaj)
        cv2.imshow("Original Frame", last_display_frame_original)
        cv2.imshow("Warped Frame", last_display_frame_warped)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    picam2.stop()
    cv2.destroyAllWindows()
    print("Program oprit.")