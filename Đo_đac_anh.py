import cv2 as cv
import numpy as np

# (A) nếu bạn muốn tự tạo ảnh nhị phân tại đây:
img  = cv.imread("khoa.png")
assert img is not None, "Không đọc được ảnh."
gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
_, bin_img = cv.threshold(gray, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)

# (B) nếu bạn đã có bin trong module basic_Open_Cv.py, dùng:
# import basic_Open_Cv as basicc
# bin_img = basicc.bin   # chú ý: module phải thật sự có biến 'bin'

# TẠO KERNEL (k) ĐÚNG CÁCH
k = cv.getStructuringElement(cv.MORPH_RECT, (3,3))   # <-- chỉ 1 giá trị trả về

# MORPHOLOGY
open_  = cv.morphologyEx(bin_img, cv.MORPH_OPEN,  k)  # mở: xóa nhiễu nhỏ
close_ = cv.morphologyEx(bin_img, cv.MORPH_CLOSE, k)  # đóng: lấp lỗ
dil    = cv.dilate(bin_img, k, iterations=1)          # giãn
ero    = cv.erode(bin_img,  k, iterations=1)          # co

# Xem nhanh kết quả
cv.imshow("bin", bin_img)
cv.imshow("open", open_)
cv.imshow("close", close_)
cv.imshow("dilate", dil)
cv.imshow("erode", ero)
cv.waitKey(0); cv.destroyAllWindows()
