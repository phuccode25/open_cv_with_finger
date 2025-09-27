import cv2 as cv                                   # nạp thư viện OpenCV và đặt bí danh 'cv'

cap = cv.VideoCapture(0)                           # mở nguồn video: 0 = webcam mặc định (hoặc thay bằng 'video.mp4')
ok, f = cap.read(); assert ok                      # đọc 1 khung hình đầu tiên; 'ok' True nếu đọc được, assert để dừng nếu lỗi

bbox = cv.selectROI("select", f, False, False)     # mở cửa sổ 'select' để bạn KÉO chuột chọn vùng cần theo dõi (ROI)
cv.destroyWindow("select")                         # đóng cửa sổ chọn ROI

tracker = cv.legacy.TrackerCSRT_create()           # tạo tracker CSRT (ổn định, theo dõi thay đổi tỉ lệ tốt)
# tracker = cv.TrackerCSRT_create()                # nếu bản OpenCV của bạn không có 'legacy', dùng dòng này
tracker.init(f, bbox)                              # khởi tạo tracker với khung hình đầu tiên 'f' và hộp 'bbox' vừa chọn

while True:                                        # vòng lặp xử lý từng khung hình video
    ok, f = cap.read()                             # đọc khung mới từ camera/video
    if not ok: break                               # hết video / lỗi đọc -> thoát vòng lặp

    ok, box = tracker.update(f)                    # CẬP NHẬT vị trí đối tượng ở khung hiện tại; trả 'ok' & bbox mới
    if ok:                                         # nếu theo dõi thành công
        x, y, w, h = map(int, box)                 # ép về int để vẽ (box thường là float)
        cv.rectangle(f, (x, y), (x+w, y+h),        # vẽ khung chữ nhật quanh đối tượng
                      (0, 255, 0), 2)
    else:                                          # nếu mất dấu / không theo dõi được
        cv.putText(f, "lost", (20, 40),            # in cảnh báo 'lost' lên khung hình
                    cv.FONT_HERSHEY_SIMPLEX, 1,
                    (0, 0, 255), 2)

    cv.imshow("track", f)                          # hiển thị kết quả tracking
    if cv.waitKey(1) & 0xFF in (27, ord('q')):     # chờ 1ms; nhấn ESC (27) hoặc 'q' để thoát
        break

cap.release()                                      # giải phóng camera / file video
cv.destroyAllWindows()                             # đóng mọi cửa sổ OpenCV
