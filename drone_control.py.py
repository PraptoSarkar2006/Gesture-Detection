import cv2
import mediapipe as mp
import math


mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

def get_dist(p1, p2):
    return math.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)

def main():
    cap = cv2.VideoCapture(0)

    
    with mp_hands.Hands(model_complexity=0, min_detection_confidence=0.5, min_tracking_confidence=0.5) as hands:
        while cap.isOpened():
            success, image = cap.read()
            if not success: break

            image = cv2.flip(image, 1)
            results = hands.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            
            command = "NONE"
            debug_info = ""

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    wrist = hand_landmarks.landmark[0]
                    
                    
                    palm_size = get_dist(wrist, hand_landmarks.landmark[9])
                    
                    thumb_open  = get_dist(hand_landmarks.landmark[4], wrist) / palm_size
                    index_open  = get_dist(hand_landmarks.landmark[8], wrist) / palm_size
                    middle_open = get_dist(hand_landmarks.landmark[12], wrist) / palm_size
                    ring_open   = get_dist(hand_landmarks.landmark[16], wrist) / palm_size
                    pinky_open  = get_dist(hand_landmarks.landmark[20], wrist) / palm_size

                    
                    #spin detection 
                    
                    if index_open > 1.2 and pinky_open > 1.2 and middle_open < 1.0:
                        command = "SPIN_360"
                        
                    
                    elif index_open > 1.2 and thumb_open > 1.2 and middle_open < 1.0 and pinky_open < 1.0:
                        command = "SPIN_180"

                    
                    elif index_open > 1.0 and index_open > middle_open + 0.2:
                        
                        # Get Direction
                        dx = hand_landmarks.landmark[8].x - hand_landmarks.landmark[5].x
                        dy = hand_landmarks.landmark[8].y - hand_landmarks.landmark[5].y
                        
                        if abs(dx) > abs(dy):
                            command = "RIGHT" if dx > 0 else "LEFT"
                        else:
                            command = "DOWN" if dy > 0 else "UP"
                            
                    else:
                        command = "NONE"

                    
                    debug_info = f"I:{index_open:.1f} M:{middle_open:.1f} P:{pinky_open:.1f}"

                    mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            #camerainterface
            cv2.rectangle(image, (0, 0), (400, 100), (0, 0, 0), -1)
            cv2.putText(image, f"CMD: {command}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
            cv2.putText(image, debug_info, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

            cv2.imshow("Gesture Control", image)
            if cv2.waitKey(5) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()