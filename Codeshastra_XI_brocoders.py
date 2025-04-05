import cv2
import numpy as np
import os
from skimage.metrics import structural_similarity as ssim
1
def compare_images(img1, img2):
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    if gray1.shape != gray2.shape:
        gray2 = cv2.resize(gray2, (gray1.shape[1], gray1.shape[0]))
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))

    # SSIM
    score, ssim_diff = ssim(gray1, gray2, full=True)
    ssim_diff = (ssim_diff * 255).astype("uint8")
    ssim_thresh = cv2.threshold(ssim_diff, 200, 255, cv2.THRESH_BINARY_INV)[1]

    # Subtraction
    diff_sub = cv2.absdiff(gray1, gray2)
    _, thresh_sub = cv2.threshold(diff_sub, 30, 255, cv2.THRESH_BINARY)

    # Contours
    contours, _ = cv2.findContours(thresh_sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour_img = img2.copy()
    for cnt in contours:
        if cv2.contourArea(cnt) > 500:
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(contour_img, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # ORB Keypoints
    orb = cv2.ORB_create()
    kp1, des1 = orb.detectAndCompute(gray1, None)
    kp2, des2 = orb.detectAndCompute(gray2, None)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = matcher.match(des1, des2)
    matches = sorted(matches, key=lambda x: x.distance)
    match_img = cv2.drawMatches(img1, kp1, img2, kp2, matches[:30], None, flags=2)

    # Show All
    cv2.imshow("Image 1", img1)
    cv2.imshow("Image 2", img2)
    cv2.imshow("SSIM Difference", ssim_thresh)
    cv2.imshow("Subtracted Differences", thresh_sub)
    cv2.imshow("Contours (Detected Changes)", contour_img)
    cv2.imshow("Keypoint Matches", match_img)
    print(f"[SSIM] Structural Similarity Score: {score:.4f}")

    cv2.waitKey(0)
    cv2.destroyAllWindows()

def real_time_detection():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not access the camera.")
        return

    prev_frame = None
    print("Real-time mode started. Press 'q' to exit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        frame = cv2.resize(frame, (640, 480))

        if prev_frame is not None:
            compare_images_live(prev_frame, frame)

        prev_frame = frame.copy()

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

def compare_images_live(prev_frame, curr_frame):
    gray1 = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)

    score, ssim_diff = ssim(gray1, gray2, full=True)
    ssim_diff = (ssim_diff * 255).astype("uint8")
    ssim_thresh = cv2.threshold(ssim_diff, 200, 255, cv2.THRESH_BINARY_INV)[1]

    diff_sub = cv2.absdiff(gray1, gray2)
    _, thresh_sub = cv2.threshold(diff_sub, 30, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(thresh_sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour_img = curr_frame.copy()
    for cnt in contours:
        if cv2.contourArea(cnt) > 500:
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(contour_img, (x, y), (x+w, y+h), (0, 255, 0), 2)

    cv2.imshow("Live Feed", curr_frame)
    cv2.imshow("SSIM Difference", ssim_thresh)
    cv2.imshow("Subtracted Differences", thresh_sub)
    cv2.imshow("Contours (Detected Changes)", contour_img)
    print(f"[SSIM Live] Score: {score:.4f}")

def capture_images_from_webcam():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Camera not accessible.")
        return

    print("Press 'c' to capture. Press 'q' to quit after 2 captures.")
    images = []
    count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        cv2.imshow("Webcam", frame)
        key = cv2.waitKey(1)

        if key == ord('c'):
            images.append(frame.copy())
            count += 1
            print(f"Captured Image {count}")
            if count == 2:
                break

        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    if len(images) == 2:
        compare_images(images[0], images[1])
    else:
        print("Not enough images captured.")

def load_images_from_disk():
    path1 = input("Enter path to Image 1: ").strip()
    path2 = input("Enter path to Image 2: ").strip()

    if not os.path.exists(path1) or not os.path.exists(path2):
        print("One or both image paths are invalid.")
        return

    img1 = cv2.imread(path1)
    img2 = cv2.imread(path2)

    if img1 is None or img2 is None:
        print("Error loading one or both images.")
        return

    compare_images(img1, img2)

# === MAIN MENU ===
def main_menu():
    print("\n--- Image Comparison Tool ---")
    print("1. Capture 2 images using webcam")
    print("2. Load 2 images from disk")
    print("3. Real-time frame comparison")
    print("4. Exit")

    while True:
        choice = input("Choose an option (1-4): ").strip()

        if choice == '1':
            capture_images_from_webcam()
        elif choice == '2':
            load_images_from_disk()
        elif choice == '3':
            real_time_detection()
        elif choice == '4':
            print("Goodbye!")
            break
        else:
            print("Invalid choice. Please try again.")

if __name__ == "__main__":
    main_menu()
