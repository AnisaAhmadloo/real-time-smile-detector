# real-time-smile-detector

```python
import cv2

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret: break
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 252, 0), 3)  
        
        roi_gray = gray[y:y+h, x:x+w]
        smiles = smile_cascade.detectMultiScale(roi_gray, 1.8, 20)
        
        if len(smiles) > 0:
            cv2.putText(frame, "You are laughing", (x,y-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 3)
         
            cv2.circle(frame, (x+30, y+30), 20, (0, 255, 255), -1)
            cv2.circle(frame, (x+w-30, y+30), 20, (0, 255, 255), -1)
            cv2.circle(frame, (x+w//2, y+h//2), 30, (0, 255, 255), -1)
        
        else:
            cv2.putText(frame, 'Please laugh', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
    
    cv2.imshow('real-time laugh Ditection project', frame)
    
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

`python````
