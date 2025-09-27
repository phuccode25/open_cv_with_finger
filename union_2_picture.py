import cv2 as cv, numpy as np                   # nạp OpenCV (cv) và NumPy (np)

img1 = cv.imread("khoa.png")                    # đọc ảnh 1 (ảnh "mẫu"/trái)
img2 = cv.imread("japan.jpg")                   # đọc ảnh 2 (ảnh "cảnh"/phải)

orb = cv.ORB_create(nfeatures=1500)             # tạo detector/descriptor ORB, tối đa 1500 keypoint
kp1, des1 = orb.detectAndCompute(img1, None)    # tìm keypoint + mô tả (descriptor) trên ảnh 1
kp2, des2 = orb.detectAndCompute(img2, None)    # tương tự cho ảnh 2

bf = cv.BFMatcher(cv.NORM_HAMMING)              # tạo brute-force matcher dùng khoảng cách Hamming (đúng cho ORB)
matches = bf.knnMatch(des1, des2, k=2)          # với mỗi descriptor ở ảnh 1, tìm 2 láng giềng gần nhất bên ảnh 2

ratio = 0.75                                    # ngưỡng ratio cho Lowe’s test (0.7–0.8 thường dùng)
good = [m for m, n in matches                   # lọc “match tốt”
        if m.distance < ratio * n.distance]     # điều kiện: khoảng cách tốt < 0.75 × khoảng cách đứng thứ 2

out = None                                      # chuẩn bị biến ảnh kết quả để hiển thị
if len(good) >= 8:                              # đủ match để ước lượng homography (tối thiểu toán học là 4, thực tế dùng >=8)
    src = np.float32([kp1[m.queryIdx].pt        # lấy toạ độ (x,y) keypoint bên ảnh 1 theo chỉ số queryIdx
                      for m in good]).reshape(-1,1,2)
    dst = np.float32([kp2[m.trainIdx].pt        # lấy toạ độ keypoint ghép bên ảnh 2 theo trainIdx
                      for m in good]).reshape(-1,1,2)

    H, mask = cv.findHomography(                # ước lượng ma trận biến đổi phẳng-phẳng (homography) giữa 2 ảnh
        src, dst,                               # các cặp điểm tương ứng
        cv.RANSAC,                              # dùng RANSAC để loại bỏ outlier (match sai)
        5.0                                     # ngưỡng reprojection (pixel); càng nhỏ càng khắt khe
    )

    inliers = [g for g, keep in                 # chỉ giữ các match là “inlier” theo mặt nạ RANSAC
               zip(good, mask.ravel().tolist()) if keep] if mask is not None else []

    out = cv.drawMatches(                       # vẽ đường nối CHỈ cho các inlier (match đúng theo mô hình H)
        img1, kp1, img2, kp2, inliers, None,
        flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )
else:
    # không đủ match: vẽ tạm một vài match tốt nhất để quan sát
    out = cv.drawMatches(
        img1, kp1, img2, kp2,
        sorted(good, key=lambda m: m.distance)[:30], None,
        flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

cv.imshow("matches (inliers only)", out)        # hiển thị ảnh ghép match
cv.waitKey(0); cv.destroyAllWindows()           # chờ phím và đóng cửa sổ
