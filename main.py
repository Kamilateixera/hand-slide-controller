import cv2
import mediapipe as mp
import pyautogui
import time

# Inicializações do MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Acesso à webcam
cap = cv2.VideoCapture(0)

# Variáveis para rastrear movimento
last_x_right = None
last_x_left = None
cooldown_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Espelha o vídeo
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # Corrige cor da imagem
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)

    if result.multi_hand_landmarks and result.multi_handedness:
        for idx, hand_landmarks in enumerate(result.multi_hand_landmarks):
            hand_type = result.multi_handedness[idx].classification[0].label
            x = int(hand_landmarks.landmark[9].x * w)
            y = int(hand_landmarks.landmark[9].y * h)

            # Desenha pontos e conexões da mão
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            cv2.circle(frame, (x, y), 10, (255, 0, 0), -1)

            now = time.time()

            # Mão direita: próximo slide
            if hand_type == "Right":
                if last_x_right is not None:
                    diff_x = last_x_right - x
                    if diff_x > 80 and (now - cooldown_time) > 1.5:
                        print("Próximo slide")
                        pyautogui.press('right')
                        cooldown_time = now
                last_x_right = x

            # Mão esquerda: slide anterior
            elif hand_type == "Left":
                if last_x_left is not None:
                    diff_x = x - last_x_left
                    if diff_x > 80 and (now - cooldown_time) > 1.5:
                        print("Slide anterior")
                        pyautogui.press('left')
                        cooldown_time = now
                last_x_left = x

    cv2.imshow("Controle de slides com as mãos", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # Tecla ESC para sair
        break

cap.release()
cv2.destroyAllWindows()