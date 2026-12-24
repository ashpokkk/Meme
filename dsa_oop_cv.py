import cv2
import time
import mediapipe as mp

BaseOption = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmark
PoseLandmarkOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningmode = mp.tasks.vision.RunningMode
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOption = mp.tasks.vision.HandLandmarkerOptions


class Kamera:
    def __init__(self):

        self.camera = cv2.VideoCapture(0)
    

        
    def cameras(self,detector):
       while True:
        success, frame = self.camera.read()

        rgbt = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        if not success:
         break
        if success:
         rgbt_f = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
         detector.detects(rgbt)
         cv2.imshow("My camera",frame)

        if cv2.waitKey(1) == ord('e'):
         break

        self.camera.release()
        cv2.destroyAllWindows()



class Detector():
      def __init__(self,action):
         self.action = action

      def convert_Image(self,frames):
         mp_Image = mp.Image (
             image_format= mp.ImageFormat.SRGB,
             data = frames
         )
         return mp_Image
      def convert_Time(self):
          timestamp_ms = int ( time.time() *  1000)
          return timestamp_ms
          

      def detects(self,frames):
        if not self.action:
            raise ValueError("Actions not in the list to detect")
        pass
    

class PoseDetector(Detector):
      def __init__(self,action):
          super().__init__(action)
          option = PoseLandmarkOptions(
              base_options = BaseOption(
                  model_asset_path = "model/pose_landmarker_lite.task"
              ),
              running_mode = VisionRunningmode.VIDEO
          )
          self.detector = PoseLandmarker.create_from_options(option)
          
      def detects(self,frames):
         mp_Image = self.convert_Image(frames)
         timestamp_ms = self.convert_Time()
         for i in range (len(self.action)):
              if self.action[i] == "shrug":
                 print("Shrug Detected")
              elif self.action[i] == "arms_crossed":
                 print("Arms Crossed Detected")

         results = self.detector.detect_for_video(
              mp_Image,
              timestamp_ms
         )
         print("Pose Detector Landmarks:", results.pose_landmarks)

class HandDetector(Detector):
       def __init__(self, action):
           super().__init__(action)
           option = HandLandmarkerOption(
               base_options = BaseOption(
                   model_asset_path = "model/hand_landmarker.task"
               ), running_mode = VisionRunningmode.VIDEO
           )
           self.detector = HandLandmarker.create_from_options(option)
       def detects(self,frames):
           mp_Image = self.convert_Image(frames)
           timestamp_ms = self.convert_Time()
           for i in range(len(self.action)):
               if self.action[i] == "hands_up":
                   print("Hands Up Detected")
               if self.action[i] == "facepalm":
                   print("Face Palm Detected")

        
           result = self.detector.detect_for_video(
                mp_Image,
                timestamp_ms
                   )
           print("Pose Detector Landmarks:", result.hand_landmarks)

class Meme():
    def meme(self):
  
  
     return 


def main():
    cam = Kamera()
    poses = ["hands_up", "facepalm", "shrug", "arms_crossed"]
    detector = Detector(poses)
    cam.cameras(detector)
    hand = HandDetector()
    pose = PoseDetector()
    pose.detects()
    hand.detects()

if __name__ == "__main__":
        main()