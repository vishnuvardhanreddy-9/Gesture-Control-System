import cv2
import mediapipe as mp
import numpy as np


class HandTracker:
    def __init__(self,
                 mode=False,
                 max_hands=1,
                 detection_confidence=0.7,
                 tracking_confidence=0.7):

        self.mode = mode
        self.max_hands = max_hands

        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=self.mode,
            max_num_hands=self.max_hands,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence
        )

        self.mp_draw = mp.solutions.drawing_utils
        self.results = None

    def find_hands(self, frame, draw=True):
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(img_rgb)

        if self.results.multi_hand_landmarks:
            for hand_landmarks in self.results.multi_hand_landmarks:
                if draw:
                    self.mp_draw.draw_landmarks(
                        frame,
                        hand_landmarks,
                        self.mp_hands.HAND_CONNECTIONS
                    )

        return frame

    def get_landmarks(self, frame):
        lm_list = []

        if self.results and self.results.multi_hand_landmarks:
            hand = self.results.multi_hand_landmarks[0]

            h, w, _ = frame.shape

            for idx, lm in enumerate(hand.landmark):
                cx = int(lm.x * w)
                cy = int(lm.y * h)
                lm_list.append([idx, cx, cy])

        return lm_list

    @staticmethod
    def distance(p1, p2):
        return np.linalg.norm(np.array(p1) - np.array(p2))

    @staticmethod
    def finger_up(lm_list, tip_id, pip_id):

        positions = {lm[0]: (lm[1], lm[2]) for lm in lm_list}

        if tip_id not in positions or pip_id not in positions:
            return False

        return positions[tip_id][1] < positions[pip_id][1]

    def fingers_status(self, lm_list):

        if not lm_list:
            return [0, 0, 0, 0, 0]

        positions = {lm[0]: (lm[1], lm[2]) for lm in lm_list}

        fingers = []

        # Improved Thumb Detection
        thumb_tip_x = positions[4][0]
        thumb_mcp_x = positions[2][0]

        if abs(thumb_tip_x - thumb_mcp_x) > 25:
            fingers.append(1)
        else:
            fingers.append(0)

        # Index Finger
        fingers.append(
            1 if positions[8][1] < positions[6][1] else 0
        )

        # Middle Finger
        fingers.append(
            1 if positions[12][1] < positions[10][1] else 0
        )

        # Ring Finger
        fingers.append(
            1 if positions[16][1] < positions[14][1] else 0
        )

        # Pinky Finger
        fingers.append(
            1 if positions[20][1] < positions[18][1] else 0
        )

        return fingers