import cv2
import numpy as np
import time
import math
from ultralytics import YOLO

# YOLO DETECTOR
class YOLODetector:
    def __init__(self, confidence_threshold=0.5, run_every_n_frames=3):
        self.model = YOLO('yolov8n.pt')
        self.confidence_threshold = confidence_threshold
        self.run_every_n_frames = run_every_n_frames

        # Classes that will cause STOP
        self.stop_classes = [
            'person', 'bicycle', 'car', 'motorcycle',
            'bus', 'truck', 'traffic light', 'stop sign'
        ]

        self.last_detections = []
        self.last_frame_count = -1

    def detect(self, frame, frame_count):
        # Skip frames for performance
        if frame_count % self.run_every_n_frames != 0:
            return self.last_detections

        # Run inference
        results = self.model(frame, verbose=False)

        obstacles = []
        for r in results:
            boxes = r.boxes
            if boxes is not None:
                for box in boxes:
                    class_id = int(box.cls[0])
                    class_name = self.model.names[class_id]
                    confidence = float(box.conf[0])

                    if class_name in self.stop_classes and confidence > self.confidence_threshold:
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        obstacles.append({
                            'class': class_name,
                            'confidence': confidence,
                            'bbox': [int(x1), int(y1), int(x2), int(y2)]
                        })

        self.last_detections = obstacles
        return obstacles

    def draw_detections(self, frame, obstacles):
        for obs in obstacles:
            x1, y1, x2, y2 = obs['bbox']
            class_name = obs['class']
            confidence = obs['confidence']

            # Color: Red for high priority, Orange for traffic light/sign
            if class_name in ['person', 'car', 'bus', 'truck']:
                color = (0, 0, 255)  # Red
            else:
                color = (0, 165, 255)  # Orange

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

            # Draw label
            label = f"{class_name} {confidence:.2f}"
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        return frame

    def should_stop(self, obstacles, frame_width, frame_height):
        if not obstacles:
            return False, "No obstacle"

        for obs in obstacles:
            class_name = obs['class']
            x1, y1, x2, y2 = obs['bbox']

            # Calculate size of obstacle in frame
            box_area = (x2 - x1) * (y2 - y1)
            frame_area = frame_width * frame_height
            area_ratio = box_area / frame_area

            # Calculate center position
            center_x = (x1 + x2) / 2
            frame_center_x = frame_width / 2

            # Traffic light and stop sign - special handling
            if class_name in ['traffic light', 'stop sign']:
                # If these are large and centered, stop
                if area_ratio > 0.05 or abs(center_x - frame_center_x) < frame_width * 0.2:
                    return True, f"{class_name} detected"

            # For people and vehicles
            elif class_name in ['person', 'bicycle', 'car', 'motorcycle', 'bus', 'truck']:
                # If obstacle is large (close) OR in center of frame
                if area_ratio > 0.08:  # Takes >8% of frame
                    return True, f"Close {class_name} ahead"
                if abs(center_x - frame_center_x) < frame_width * 0.15 and area_ratio > 0.04:
                    return True, f"{class_name} directly ahead"

        return False, "Path clear"


# LANE DETECTION FUNCTIONS
def convert_to_grayscale(image):
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def apply_gaussian_blur(image, kernel_size=(15, 15)):
    return cv2.GaussianBlur(image, kernel_size, 0)


def apply_canny(image, low_threshold, high_threshold):
    return cv2.Canny(image, low_threshold, high_threshold)


def region_of_interest(image):
    height = image.shape[0]
    polygons = np.array([[
        (0, height), (0, 550), (650, 65), (1300, 550), (1300, height)
    ]])
    mask = np.zeros_like(image)
    cv2.fillPoly(mask, polygons, 255)
    masked_image = cv2.bitwise_and(image, mask)
    return masked_image


def detect_lines(image):
    lines = cv2.HoughLinesP(image, 2, np.pi / 180, 100, np.array([]), minLineLength=40, maxLineGap=5)
    vertical_lines = []
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
            angle = abs(angle)
            if (15 < angle < 75) or (105 < angle < 165):
                vertical_lines.append(line)
    return vertical_lines


def display_lines(image, lines):
    line_image = np.zeros_like(image)
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line.reshape(4)
            cv2.line(line_image, (x1, y1), (x2, y2), (139, 0, 0), 10)
    return line_image


def combine_images(base_image, overlay_image, alpha=0.8, beta=1, gamma=1):
    return cv2.addWeighted(base_image, alpha, overlay_image, beta, gamma)


def get_line_directions(lines):
    left_slopes = []
    right_slopes = []

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line.reshape(4)
            if x2 == x1:
                continue
            slope = (y2 - y1) / (x2 - x1)

            # REDUCED THRESHOLDS - More sensitive for curves
            if slope < -0.3:  # Was -0.5
                left_slopes.append(slope)
            elif slope > 0.3:  # Was 0.5
                right_slopes.append(slope)

    return left_slopes, right_slopes


def decide_direction(left_slopes, right_slopes):
    # Case 1: No lanes
    if not left_slopes and not right_slopes:
        return "No Lanes Detected"

    # Calculate average slopes
    avg_left = np.mean(left_slopes) if left_slopes else 0
    avg_right = np.mean(right_slopes) if right_slopes else 0

    # Case 2: Both lanes detected
    if left_slopes and right_slopes:
        # If both have small slopes → straight
        if abs(avg_left) < 0.8 and avg_right < 0.8:
            return "Forward"
        # Left curve (left slope more negative, right slope small positive)
        elif avg_left < -0.8 and avg_right < 0.5:
            return "Left"
        # Right curve (right slope larger, left slope small negative)
        elif avg_right > 0.8 and avg_left > -0.5:
            return "Right"
        else:
            return "Forward"

    # Case 3: Only left lane detected
    elif left_slopes and not right_slopes:
        # Negative slope means line goes left → road curves left
        if avg_left < -0.3:
            return "Left"
        else:
            return "Unknown"

    # Case 4: Only right lane detected
    elif right_slopes and not left_slopes:
        # Positive slope means line goes right → road curves right
        if avg_right > 0.3:
            return "Right"
        else:
            return "Unknown"

    return "Unknown"


def steering_decision(image, lines):
    if lines is None or len(lines) == 0:
        return "No Lanes Detected"

    height, width, _ = image.shape
    frame_center = width / 2

    lane_x_positions = []
    left_x_positions = []
    right_x_positions = []

    for line in lines:
        x1, y1, x2, y2 = line.reshape(4)
        lane_x_positions.extend([x1, x2])

        # Calculate slope to determine if left or right lane
        if x2 != x1:
            slope = (y2 - y1) / (x2 - x1)
            if slope < 0:  # Left lane
                left_x_positions.extend([x1, x2])
            else:  # Right lane
                right_x_positions.extend([x1, x2])

    if not lane_x_positions:
        return "No Lanes Detected"

    # If only one lane is detected, use that lane's position for steering
    if left_x_positions and not right_x_positions:
        # Only left lane - road curves left, steer left
        lane_center = np.mean(left_x_positions)
    elif right_x_positions and not left_x_positions:
        # Only right lane - road curves right, steer right
        lane_center = np.mean(right_x_positions)
    else:
        # Both lanes present
        lane_center = np.mean(lane_x_positions)

    deviation = lane_center - frame_center

    # More sensitive thresholds for curves
    if abs(deviation) < 50:  # Was 70
        return "Straight"
    elif deviation < -50:  # Was -70
        return "Left"
    else:
        return "Right"

def fill_lane_area(frame, lines, color=(0, 255, 255)):
    if lines is None:
        return frame
    left_points = []
    right_points = []
    for line in lines:
        x1, y1, x2, y2 = line.reshape(4)
        slope = (y2 - y1) / (x2 - x1 + 1e-6)
        if slope < 0:
            left_points += [(x1, y1), (x2, y2)]
        else:
            right_points += [(x1, y1), (x2, y2)]
    if left_points and right_points:
        left_points = sorted(left_points, key=lambda point: point[1], reverse=True)
        right_points = sorted(right_points, key=lambda point: point[1])
        polygon_points = np.array(left_points + right_points, dtype=np.int32)
        cv2.fillPoly(frame, [polygon_points], color)
    return frame


def BGR_white_mask(image1):
    image = np.copy(image1)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lower_white = np.array([0, 35, 20])
    upper_white = np.array([35, 255, 255])
    mask = cv2.inRange(hsv, lower_white, upper_white)
    return mask


def BGR_yellow_mask(image1):
    image = np.copy(image1)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lower_yellow = np.array([0, 35, 20])
    upper_yellow = np.array([35, 255, 255])
    mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
    return mask


def BGR_grey_mask(image1):
    image = np.copy(image1)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lower_gray = np.array([0, 0, 5])
    upper_gray = np.array([180, 40, 255])
    mask = cv2.inRange(hsv, lower_gray, upper_gray)
    return mask


def objectDetection(road_area, combined_mask, combo_image, COLOUR):
    lower_colour = np.array(COLOUR)
    upper_colour = np.array(COLOUR)
    pink_mask = cv2.inRange(road_area, lower_colour, upper_colour)
    object_mask = cv2.bitwise_and(pink_mask, cv2.bitwise_not(combined_mask))
    _, binary_mask = cv2.threshold(object_mask, 254, 255, cv2.THRESH_BINARY)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    max_area = 0
    largest_label = 0
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area > max_area:
            max_area = area
            largest_label = i
    detected = False
    if max_area > 700:
        largest_component_mask = np.uint8((labels == largest_label) * 255)
        contours, _ = cv2.findContours(largest_component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(combo_image, contours, -1, (0, 0, 255), 4)
        detected = True
    return combo_image, detected



# HYBRID PROCESSING FRAME

def process_frame(frame, frame_count, yolo_detector, cca_enabled=True):
    COLOUR = [0, 255, 0]  # Green for road area

    lane_image = np.copy(frame)

    #Lane detection
    yellow_mask = BGR_yellow_mask(lane_image)
    white_mask = BGR_white_mask(lane_image)
    yellow_white_mask = yellow_mask + white_mask
    blur = apply_gaussian_blur(yellow_white_mask)
    canny = apply_canny(blur, 50, 150)
    cropped_image = region_of_interest(canny)
    lines = detect_lines(cropped_image)

    line_image = display_lines(lane_image, lines)
    road_area = np.copy(lane_image)
    road_area = fill_lane_area(road_area, lines, color=tuple(COLOUR))
    final_road_image = cv2.addWeighted(road_area, 0.6, line_image, 0.3, 0)
    line_image = apply_gaussian_blur(line_image, (5, 5))

    greymask = BGR_grey_mask(lane_image)
    combined_mask = yellow_white_mask + greymask

    # Get lane decisions
    left_slopes, right_slopes = get_line_directions(lines)
    lane_direction = decide_direction(left_slopes, right_slopes)
    steering_direction = steering_decision(frame, lines)

    # Combine base image
    combo_image = combine_images(final_road_image, line_image)

    # CCA Object Detection (backup)
    cca_object_detected = False
    if cca_enabled:
        combo_image, cca_object_detected = objectDetection(road_area, combined_mask, combo_image, COLOUR)

    # YOLO Detection
    yolo_obstacles = yolo_detector.detect(frame, frame_count)
    combo_image = yolo_detector.draw_detections(combo_image, yolo_obstacles)

    # Hybrid Decision Making
    frame_height, frame_width = combo_image.shape[:2]

    # Priority 1: YOLO says stop
    yolo_stop, yolo_reason = yolo_detector.should_stop(yolo_obstacles, frame_width, frame_height)

    # Priority 2: CCA says stop
    cca_stop = cca_object_detected

    # Final decision
    if yolo_stop:
        final_action = "STOP"
        final_reason = yolo_reason
        color = (0, 0, 255)  # Red
    elif cca_stop:
        final_action = "STOP"
        final_reason = "Obstacle detected (CCA)"
        color = (0, 0, 255)  # Red
    else:
        final_action = "GO"
        final_reason = lane_direction if lane_direction != "No Lanes Detected" else "Proceed with caution"
        color = (0, 255, 0)  # Green

    # Display text on frame
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Lane info
    cv2.putText(combo_image, f'Lane: {lane_direction}', (50, 50), font, 1, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(combo_image, f'Steering: {steering_direction}', (50, 100), font, 1, (255, 255, 255), 2, cv2.LINE_AA)

    # CCA info
    if cca_object_detected:
        cv2.putText(combo_image, 'CCA: Obstacle Detected', (50, 150), font, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
    else:
        cv2.putText(combo_image, 'CCA: Clear', (50, 150), font, 0.8, (0, 255, 0), 2, cv2.LINE_AA)

    # YOLO info
    if yolo_obstacles:
        yolo_text = f'YOLO: {len(yolo_obstacles)} obstacle(s)'
        cv2.putText(combo_image, yolo_text, (50, 200), font, 0.8, (0, 165, 255), 2, cv2.LINE_AA)
    else:
        cv2.putText(combo_image, 'YOLO: Clear', (50, 200), font, 0.8, (0, 255, 0), 2, cv2.LINE_AA)

    # FINAL DECISION (Large text)
    final_text = f'{final_action}: {final_reason}'
    cv2.putText(combo_image, final_text, (50, 270), font, 1.2, color, 3, cv2.LINE_AA)

    return combo_image



# VIDEO PROCESSING
def process_video(video_path, frame_skip=2):
    cap = cv2.VideoCapture(video_path)

    # Initialize YOLO detector
    yolo_detector = YOLODetector(confidence_threshold=0.5, run_every_n_frames=3)

    frame_count = 0
    processed_count = 0
    start_time = time.time()

    print("=" * 50)
    print("HYBRID SELF-DRIVING SYSTEM")
    print("Lane Detection + YOLO + CCA")
    print("=" * 50)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        if frame_count % frame_skip != 0:
            continue

        processed_count += 1
        frame = cv2.resize(frame, (1300, 700))
        # Process frame with hybrid system
        processed_frame = process_frame(frame, processed_count, yolo_detector, cca_enabled=True)
        # Calculate and display FPS
        elapsed = time.time() - start_time
        fps = processed_count / elapsed if elapsed > 0 else 0
        cv2.putText(processed_frame, f'FPS: {fps:.1f}', (50, 320),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2, cv2.LINE_AA)

        # Show output
        cv2.imshow('Hybrid Self-Driving System', processed_frame)

        # Exit on 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    print(f"\nProcessing complete")
    print(f"Total frames processed: {processed_count}")
    print(f"Average FPS: {fps:.1f}")



# MAIN
def main():
    #video_path = 0
    video_path = 'finaltest.mp4'

    process_video(video_path, frame_skip=2)


if __name__ == "__main__":
    main()