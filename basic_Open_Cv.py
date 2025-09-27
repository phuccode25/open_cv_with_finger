import cv2 as CV
import numpy as np
import cv2 as cv
import numpy as np

img  = cv.imread("khoa.png")
assert img is not None, "Không đọc được ảnh (sai đường dẫn / quyền truy cập)."

gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
cv.imwrite("out.png", gray)

# Tiền xử lý
blur  = cv.GaussianBlur(gray, (5,5), 0)                # khử nhiễu
edges = cv.Canny(blur, 100, 200)                       # phát hiện cạnh (nên dùng blur trước)

_, bin_otsu = cv.threshold(                            # Otsu (ánh sáng khá đồng đều)
    gray, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU
)

ada = cv.adaptiveThreshold(                            # Ánh sáng KHÔNG đều -> dùng adaptive
    gray, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv.THRESH_BINARY, 31, 5
)

# (tuỳ chọn) làm sạch hậu ngưỡng
k = cv.getStructuringElement(cv.MORPH_RECT, (3,3))
ada_clean = cv.morphologyEx(ada, cv.MORPH_OPEN, k, iterations=1)

# Xem thử (nhấn phím bất kỳ để đóng)
cv.imshow("gray", gray)
cv.imshow("edges", edges)
cv.imshow("bin_otsu", bin_otsu)
cv.imshow("adaptive", ada)
cv.imshow("adaptive_clean", ada_clean)
cv.waitKey(0); cv.destroyAllWindows()
