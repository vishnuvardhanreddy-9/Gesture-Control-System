import cv2
import pyautogui
import time
import numpy as np

from hand_tracker import HandTracker
from audio_controller import AudioController

cap = cv2.VideoCapture(0)

tracker = HandTracker()
audio = AudioController()

last_action_time = 0
cooldown = 1.5

MIN_DIST = 20
MAX_DIST = 180

while True:

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    tracker.find_hands(frame)

    lm_list = tracker.get_landmarks(frame)

    gesture = "No Hand"

    if lm_list:

        current_time = time.time()

        index_up = tracker.finger_up(lm_list, 8, 6)
        middle_up = tracker.finger_up(lm_list, 12, 10)
        ring_up = tracker.finger_up(lm_list, 16, 14)
        pinky_up = tracker.finger_up(lm_list, 20, 18)

        cv2.putText(
            frame,
            f"I:{index_up} M:{middle_up} R:{ring_up} P:{pinky_up}",
            (20, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

        id_to_pos = {lm[0]: (lm[1], lm[2]) for lm in lm_list}

        # PLAY / PAUSE
        if index_up and middle_up and ring_up and pinky_up:

            gesture = "PLAY / PAUSE"

            if current_time - last_action_time > cooldown:
                pyautogui.press("space")
                last_action_time = current_time

        # MUTE
        elif index_up and middle_up and ring_up and not pinky_up:

            gesture = "MUTE"

            if current_time - last_action_time > cooldown:
                audio.mute()
                last_action_time = current_time

        # VOLUME CONTROL
        elif index_up and middle_up and not ring_up:

            gesture = "VOLUME CONTROL"

            if 8 in id_to_pos and 12 in id_to_pos:

                p1 = id_to_pos[8]
                p2 = id_to_pos[12]

                cv2.circle(frame, p1, 8, (0, 255, 0), -1)
                cv2.circle(frame, p2, 8, (0, 255, 0), -1)

                cv2.line(frame, p1, p2, (255, 0, 0), 3)

                dist = tracker.distance(p1, p2)

                volume = np.interp(
                    dist,
                    [MIN_DIST, MAX_DIST],
                    [0, 1]
                )

                audio.unmute()
                audio.set_volume(volume)

                cv2.putText(
                    frame,
                    f"VOL {int(volume * 100)}%",
                    (20, 150),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2
                )

        # NEXT SONG
        elif index_up and not middle_up and not ring_up and not pinky_up:

            gesture = "NEXT SONG"

            if current_time - last_action_time > cooldown:
                pyautogui.press("right")
                last_action_time = current_time

        # PREVIOUS SONG
        elif pinky_up and not index_up and not middle_up and not ring_up:

            gesture = "PREVIOUS SONG"

            if current_time - last_action_time > cooldown:
                pyautogui.press("left")
                last_action_time = current_time

        # SCREENSHOT
        elif not index_up and not middle_up and not ring_up and not pinky_up:

            gesture = "SCREENSHOT"

            if current_time - last_action_time > cooldown:
                screenshot = pyautogui.screenshot()
                screenshot.save(
                    f"screenshot_{int(time.time())}.png"
                )
                last_action_time = current_time

        cv2.putText(
            frame,
            gesture,
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            3
        )

    cv2.imshow("Gesture Control System", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()