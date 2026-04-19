import cv2
from deepface import DeepFace

face_cap = cv2.CascadeClassifier(
    "C:/Users/Admin/anaconda3/Lib/site-packages/cv2/data/haarcascade_frontalface_default.xml"
)

video_cap = cv2.VideoCapture(0)

while True:
    ret, video_data = video_cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(video_data, cv2.COLOR_BGR2GRAY)

    faces = face_cap.detectMultiScale(gray, 1.1, 5)

    for (x, y, w, h) in faces:
        face = video_data[y:y+h, x:x+w]

        try:
            result = DeepFace.analyze(face, actions=['emotion'], enforce_detection=False)
            emotion = result[0]['dominant_emotion']

            cv2.rectangle(video_data, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(video_data, emotion, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        except:
            pass

    cv2.imshow("Emotion Detector", video_data)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video_cap.release()
cv2.destroyAllWindows()
