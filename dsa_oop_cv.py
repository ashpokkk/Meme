
import cv2
import time
import mediapipe as mp


# MediaPipe aliases
BaseOption = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions


class Kamera:
    def __init__(self):
        self.camera = cv2.VideoCapture(0)

    def cameras(self, detectors):
        
        while True:
            success, frame = self.camera.read()

            if not success:
                break

            timestamp_ms = detectors[0].convert_Time()
            rgb_frame = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            for detector in detectors:
                detector.detects(rgb_frame,timestamp_ms)

            cv2.imshow("My camera", frame)

            if cv2.waitKey(1) == ord('e'):
                break

        self.camera.release()
        cv2.destroyAllWindows()


class Detector:
    def __init__(self, action):
        self.action = action

    def convert_Image(self, frames):
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=frames
        )
        return mp_image

    def convert_Time(self):
        timestamp_ms = int(time.time() * 1000)
        return timestamp_ms

    def detects(self, frames):
        if not self.action:
            raise ValueError("Actions not in the list to detect")


class PoseDetector(Detector):
    def __init__(self, action):
        super().__init__(action)

        option = PoseLandmarkerOptions(
            base_options=BaseOption(
                model_asset_path="model/pose_landmarker_lite.task"
            ),
            running_mode=VisionRunningMode.VIDEO
        )

        self.detector = PoseLandmarker.create_from_options(option)

    def detects(self, frames,timestamp_ms):
        mp_image = self.convert_Image(frames)

        results = self.detector.detect_for_video(
            mp_image,
            timestamp_ms
        )

        print("Pose Detector Landmarks:", results.pose_landmarks)


class HandDetector(Detector):
    def __init__(self, action):
        super().__init__(action)

        option = HandLandmarkerOptions(
            base_options=BaseOption(
                model_asset_path="model/hand_landmarker.task"
            ),
            running_mode=VisionRunningMode.VIDEO
        )

        self.detector = HandLandmarker.create_from_options(option)

    def detects(self, frames, timestamp_ms):
        mp_image = self.convert_Image(frames)

        result = self.detector.detect_for_video(
            mp_image,
            timestamp_ms
        )

        print("Hand Detector Landmarks:", result.hand_landmarks)


class Meme:
    def meme(self):
        pass


def main():
    cam = Kamera()

    poses = ["shrug", "arms_crossed"]
    hands = ["hands_up", "facepalm"]

    pose = PoseDetector(poses)
    hand = HandDetector(hands)

    cam.cameras([pose, hand])


if __name__ == "__main__":
    main()
