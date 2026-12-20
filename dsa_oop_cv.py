import cv2
import mediapipe as mp

class Kamera:
    def __init__(self):

        self.camera = cv2.VideoCapture(0)

        

while True:
    success, frame = self.camera.read()

    if not success:
        break
    cv2.imshow("My camera", frame)

    if cv2.waitKey(1) == ord('e'):
        break

self.camera.release()
cv2.destroyAllWindows()

class Detector:
      def __init__(self,action):
         self.action = action

      def detects(self):
        if not self.action:
            raise ValueError("Actions not in the list to detect")
        pass

class PoseDetector(Detector):
      def detects(self):
         super().detects()
         for i in range (len(self.action)):
             if self.action[i] == "shrug":
                 print("Shrug Detected")
             elif self.action[i] == "arms_crossed":
                 print("Arms Crossed Detected")


class HandDetector(Detector):
       def detects(self):
           super().detects()
           for i in range(len(self.action)):
               if self.action[i] == "hands_up":
                   print("Hands Up Detected")
               if self.action[i] == "facepalm":
                   print("Face Palm Detected")

class Meme():
    def meme(self):
  
  
     return 


def main():
    ##cam = Kamera()
    poses = ["hands_up", "facepalm", "shrug", "arms_crossed"]
    detect = Detector(poses)
    hand = HandDetector(poses)
    pose = PoseDetector(poses)

    hand.detects()
    pose.detects()

    


if __name__ == "__main__":
        main()