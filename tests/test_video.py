
import cv2
import numpy as np
from pathlib import Path


class OpticalFlowKeyframeSelector:
    def __init__(
        self,
        min_features=100,
        max_features=500,
        min_displacement=3.0,
        max_displacement=30.0,
        min_tracked_ratio=0.5,
        grid_size=(4, 4),
        min_grid_coverage=0.25
    ):
        self.min_features = min_features
        self.max_features = max_features

        # Motion thresholds in pixels
        self.min_displacement = min_displacement
        self.max_displacement = max_displacement

        self.min_tracked_ratio = min_tracked_ratio

        self.grid_size = grid_size
        self.min_grid_coverage = min_grid_coverage

        self.lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(
                cv2.TERM_CRITERIA_EPS |
                cv2.TERM_CRITERIA_COUNT,
                30,
                0.01
            )
        )

        self.feature_params = dict(
            maxCorners=max_features,
            qualityLevel=0.01,
            minDistance=10,
            blockSize=7
        )

        self.keyframe_gray = None
        self.keyframe_points = None
        self.keyframe_index = None

    def detect_features(self, gray):
        points = cv2.goodFeaturesToTrack(
            gray,
            mask=None,
            **self.feature_params
        )

        return points

    def grid_coverage(self, points, image_shape):
        if points is None or len(points) == 0:
            return 0.0

        h, w = image_shape[:2]
        rows, cols = self.grid_size

        pts = points.reshape(-1, 2)

        gx = np.clip(
            (pts[:, 0] / w * cols).astype(int),
            0, cols - 1
        )

        gy = np.clip(
            (pts[:, 1] / h * rows).astype(int),
            0, rows - 1
        )

        occupied = set(zip(gx, gy))

        return len(occupied) / (rows * cols)

    def initialize(self, gray, frame_index):
        self.keyframe_gray = gray.copy()
        self.keyframe_points = self.detect_features(gray)
        self.keyframe_index = frame_index

    def process(self, gray, frame_index):
        # Initialize first keyframe
        if self.keyframe_gray is None:
            self.initialize(gray, frame_index)

            return True, {
                "reason": "initial",
                "median_flow": 0.0,
                "tracked": 0,
                "coverage": 0.0
            }

        if (self.keyframe_points is None or
                len(self.keyframe_points) < self.min_features):
            self.initialize(gray, frame_index)

            return True, {
                "reason": "reinitialize",
                "median_flow": 0.0,
                "tracked": 0,
                "coverage": 0.0
            }

        # Track features directly from the last keyframe
        next_points, status, error = cv2.calcOpticalFlowPyrLK(
            self.keyframe_gray,
            gray,
            self.keyframe_points,
            None,
            **self.lk_params
        )

        if next_points is None:
            self.initialize(gray, frame_index)

            return True, {
                "reason": "tracking_failed",
                "median_flow": 0.0,
                "tracked": 0,
                "coverage": 0.0
            }

        status = status.reshape(-1).astype(bool)

        # Reject failed and unreliable tracks
        old_pts = self.keyframe_points.reshape(-1, 2)[status]
        new_pts = next_points.reshape(-1, 2)[status]

        if error is not None:
            err = error.reshape(-1)[status]
            good = err < 20.0

            old_pts = old_pts[good]
            new_pts = new_pts[good]

        n_tracked = len(new_pts)

        if n_tracked < self.min_features:
            self.initialize(gray, frame_index)

            return True, {
                "reason": "too_few_tracks",
                "median_flow": 0.0,
                "tracked": n_tracked,
                "coverage": 0.0
            }

        # Optical flow displacement
        flow = new_pts - old_pts

        displacement = np.linalg.norm(flow, axis=1)

        median_flow = np.median(displacement)
        p75_flow = np.percentile(displacement, 75)

        # Tracking ratio
        tracking_ratio = n_tracked / len(self.keyframe_points)

        # Spatial distribution
        coverage = self.grid_coverage(
            new_pts, gray.shape
        )

        # Adaptive keyframe selection
        motion_enough = median_flow >= self.min_displacement
        motion_too_large = median_flow >= self.max_displacement

        tracking_good = (
            tracking_ratio >= self.min_tracked_ratio
        )

        distribution_good = (
            coverage >= self.min_grid_coverage
        )

        select = (
            motion_enough and
            tracking_good and
            distribution_good
        ) or motion_too_large

        if select:
            self.initialize(gray, frame_index)
            reason = "motion"
        else:
            reason = "skip"

        return select, {
            "reason": reason,
            "median_flow": float(median_flow),
            "p75_flow": float(p75_flow),
            "tracked": n_tracked,
            "tracking_ratio": float(tracking_ratio),
            "coverage": float(coverage)
        }


def extract_keyframes(
    video_path,
    output_dir="selected_frames",
    min_displacement=3.0,
    max_displacement=30.0,
    video_output=None
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    selector = OpticalFlowKeyframeSelector(
        min_displacement=min_displacement,
        max_displacement=max_displacement
    )

    frame_index = 0
    selected_indices = []

    while True:
        ret, frame = cap.read()
        
        if not ret:
            break
        width, height = frame.shape[1], frame.shape[0]
        gray = cv2.cvtColor(
            frame, cv2.COLOR_BGR2GRAY
        )

        selected, info = selector.process(
            gray, frame_index
        )

        if selected:
            filename = output_dir / f"frame_{frame_index:06d}.png"
            cv2.imwrite(str(filename), frame)

            selected_indices.append(frame_index)

            print(
                f"Selected frame {frame_index:6d} | "
                f"reason={info['reason']}"
            )
        elif frame_index % 30 == 0:
            print(
                f"Frame {frame_index:6d} | "
                f"flow={info['median_flow']:.2f} px | "
                f"tracks={info['tracked']} | "
                f"coverage={info['coverage']:.2f}"
            )

        frame_index += 1

    cap.release()

    print("\nVideo preprocessing completed.")
    print("Total frames:", frame_index)
    print("Selected keyframes:", len(selected_indices))

    if video_output is not None:
        # Create a video from the selected frames
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(video_output), fourcc, 10.0, (width, height))

        for idx in selected_indices:
            frame_path = output_dir / f"frame_{idx:06d}.png"
            frame = cv2.imread(str(frame_path))
            out.write(frame)

        out.release()
        print(f"Selected frames video saved to: {video_output}")

    return selected_indices


# Example
selected = extract_keyframes(
    video_path="videos/IMG_9981.MOV",
    output_dir="keyframes",
    min_displacement=3.0,
    max_displacement=30.0,
    video_output="videos/IMG_9981_selected.mp4",
)
