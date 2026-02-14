import cv2
import mediapipe as mp
import math
import random

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def get_dist(p1, p2):
    return math.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)

def main():
    cap = cv2.VideoCapture(0)
    
    # Initialize Media Pipe Hands
    with mp_hands.Hands(model_complexity=0, min_detection_confidence=0.5, min_tracking_confidence=0.5) as hands:
        while cap.isOpened():
            success, image = cap.read()
            if not success: break

            image = cv2.flip(image, 1)
            h, w, _ = image.shape
            results = hands.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            
            command = "NONE"
            debug_info = ""

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    wrist = hand_landmarks.landmark[0]
                    
                    # Normalizing scale 
                    palm_size = get_dist(wrist, hand_landmarks.landmark[9])
                    
                    # Calculate each finger
                    thumb_open  = get_dist(hand_landmarks.landmark[4], wrist) / palm_size
                    index_open  = get_dist(hand_landmarks.landmark[8], wrist) / palm_size
                    middle_open = get_dist(hand_landmarks.landmark[12], wrist) / palm_size
                    ring_open   = get_dist(hand_landmarks.landmark[16], wrist) / palm_size
                    pinky_open  = get_dist(hand_landmarks.landmark[20], wrist) / palm_size

                    # GESTURE LOGIC

                    # 1. DANCE MODE 
                    if thumb_open > 1.3 and index_open < 1.0 and middle_open < 1.0 and pinky_open < 1.0:
                        command = "DANCE"
                        # Disco Effect: Draw random neon circles
                        for _ in range(5):
                            cv2.circle(image, (random.randint(0, w), random.randint(0, h)), 
                                       random.randint(10, 50), 
                                       (random.randint(0,255), random.randint(0,255), random.randint(0,255)), -1)

                    # 2. SPIN_360
                    elif index_open > 1.2 and pinky_open > 1.2 and middle_open < 1.0:
                        command = "SPIN_360"
                        
                    
                    elif index_open > 1.2 and thumb_open > 1.2 and middle_open < 1.0 and pinky_open < 1.0:
                        command = "SPIN_180"

                    
                    elif index_open > 1.0 and index_open > middle_open + 0.2:
                        dx = hand_landmarks.landmark[8].x - hand_landmarks.landmark[5].x
                        dy = hand_landmarks.landmark[8].y - hand_landmarks.landmark[5].y
                        
                        if abs(dx) > abs(dy):
                            command = "RIGHT" if dx > 0 else "LEFT"
                        else:
                            command = "DOWN" if dy > 0 else "UP"
                    
                    else:
                        command = "NONE"

                    debug_info = f"T:{thumb_open:.1f} I:{index_open:.1f} M:{middle_open:.1f}"
                    mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # UI 
            
            overlay = image.copy()
            cv2.rectangle(overlay, (0, 0), (450, 110), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.6, image, 0.4, 0, image)

            # Command showing
            color = (0, 255, 0) if command != "DANCE" else (random.randint(100,255), random.randint(100,255), 255)
            cv2.putText(image, f"CMD: {command}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)
            cv2.putText(image, debug_info, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

            cv2.imshow("Gesture Control - Dance Edition", image)
            if cv2.waitKey(5) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()