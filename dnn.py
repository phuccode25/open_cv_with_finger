from pathlib import Path                     # Thư viện xử lý đường dẫn “an toàn” trên mọi hệ
import numpy as np                           # NumPy: mảng số học
import cv2 as cv                             # OpenCV: thị giác máy tính

# ===== 0) ĐƯỜNG DẪN =====
MODEL = Path(r"C:\models\yolov8n.onnx")     # Đường dẫn tuyệt đối tới file ONNX (không dấu/space để tránh lỗi)
IMG   = Path(r"C:\models\khoa.png")         # Đường dẫn tuyệt đối tới ảnh test
assert MODEL.exists(), MODEL                # Khẳng định: nếu không tồn tại -> báo lỗi ngay
assert IMG.exists(),   IMG                  # Khẳng định: ảnh phải tồn tại

# ===== 1) LETTERBOX: giữ tỉ lệ, thêm viền để vừa khung 640x640 =====
def letterbox(im, new_shape=(640, 640), color=(114,114,114)):  # Hàm resize + padding ảnh đúng chuẩn YOLO
    h, w = im.shape[:2]                                        # Lấy chiều cao, rộng ảnh gốc
    r = min(new_shape[0] / h, new_shape[1] / w)                # Tỉ lệ thu phóng nhỏ nhất để vừa khung
    new_unpad = (int(round(w * r)), int(round(h * r)))         # Kích thước sau khi resize, chưa padding
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]  # Phần thiếu theo rộng/cao
    dw, dh = dw / 2, dh / 2                                    # Chia đều padding hai bên
    im = cv.resize(im, new_unpad, interpolation=cv.INTER_LINEAR)       # Resize ảnh theo tỉ lệ r
    top, bottom = int(round(dh-0.1)), int(round(dh+0.1))       # Padding trên/dưới (làm tròn)
    left, right = int(round(dw-0.1)), int(round(dw+0.1))       # Padding trái/phải (làm tròn)
    im = cv.copyMakeBorder(im, top, bottom, left, right,       # Thêm viền màu xám 114
                           cv.BORDER_CONSTANT, value=color)
    return im, r, (dw, dh)                                     # Trả ảnh đã letterbox, tỉ lệ r, padding (dw,dh)

# ===== 2) NẠP ẢNH (cách an toàn với đường dẫn Unicode) =====
buf = np.fromfile(str(IMG), dtype=np.uint8)                    # Đọc byte thô từ file (tránh lỗi Unicode Windows)
img0 = cv.imdecode(buf, cv.IMREAD_COLOR); assert img0 is not None  # Giải mã bytes -> ảnh BGR, đảm bảo đọc OK
H0, W0 = img0.shape[:2]                                        # Lưu kích thước ảnh gốc (cao, rộng)

# ===== 3) TẠO BLOB ĐẦU VÀO =====
inp_size = (640, 640)                                          # Kích thước đầu vào chuẩn của YOLO
img_lb, r, (dw, dh) = letterbox(img0, inp_size)                # Letterbox ảnh: nhận về ảnh đã pad, tỉ lệ, padding
blob = cv.dnn.blobFromImage(img_lb, 1/255.0, inp_size,         # Tạo blob (tensor) cho DNN:
                            swapRB=True, crop=False)           # - scale 1/255 chuẩn hoá, - BGR->RGB, - không crop

# ===== 4) NẠP MODEL & SUY LUẬN =====
net = cv.dnn.readNet(str(MODEL))                               # Nạp mạng từ file ONNX
net.setPreferableBackend(cv.dnn.DNN_BACKEND_OPENCV)            # Chọn backend OpenCV
net.setPreferableTarget(cv.dnn.DNN_TARGET_CPU)                 # Chạy trên CPU (đổi CUDA nếu build có)
net.setInput(blob)                                             # Gán blob làm input cho mạng
outs = net.forward()                                           # Chạy suy luận -> tensor output (tuỳ kiến trúc)

# ===== 5) HÀM GIẢI MÃ YOLOv5/YOLOv8 + NMS =====
def decode_yolo(out, conf_thres=0.25, iou_thres=0.45):         # Giải mã output sang (boxes, scores, class_ids)
    if isinstance(out, (list, tuple)):                         # Một số model trả list head -> lấy head đầu
        out = out[0]

    boxes, scores, cls_ids = [], [], []                        # Mảng kết quả sau cùng

    if out.ndim == 3 and out.shape[2] == 85:                   # YOLOv5: shape (1, N, 85) = [x y w h obj p1..pK]
        pred = out[0]                                          # (N,85)
        xywh = pred[:, :4]                                     # Toạ độ tâm (x,y) + w,h (theo ảnh 640x640)
        obj  = pred[:, 4]                                      # Objectness score
        cls  = pred[:, 5:]                                     # Xác suất các lớp
        cls_id = np.argmax(cls, axis=1)                        # Lớp có xác suất cao nhất
        cls_sc = cls.max(axis=1)                               # Giá trị xác suất lớn nhất
        conf = obj * cls_sc                                    # Độ tin cậy cuối cùng = obj * prob
        keep = conf >= conf_thres                              # Lọc theo ngưỡng conf
        xywh, conf, cls_id = xywh[keep], conf[keep], cls_id[keep]

    elif out.ndim == 3 and out.shape[1] == 84:                 # YOLOv8: shape (1, 84, N) -> transpose -> (N,84)
        pred = out[0].transpose(1, 0)                          # (N,84)
        xywh = pred[:, :4]                                     # (x,y,w,h) (không có obj riêng)
        cls  = pred[:, 4:]                                     # Xác suất các lớp
        cls_id = np.argmax(cls, axis=1)                        # Lấy lớp xác suất cao nhất
        conf = cls.max(axis=1)                                 # Dùng trực tiếp prob lớp làm conf
        keep = conf >= conf_thres                              # Lọc theo ngưỡng conf
        xywh, conf, cls_id = xywh[keep], conf[keep], cls_id[keep]
    else:
        print("Output shape lạ:", out.shape)                   # Nếu không đúng 2 định dạng trên -> báo
        return [], [], []

    # ---- Chuyển xywh(tâm) -> xywh(góc trái) theo ảnh letterbox 640x640 ----
    x = xywh[:,0] - xywh[:,2]/2                                # x1 = cx - w/2
    y = xywh[:,1] - xywh[:,3]/2                                # y1 = cy - h/2
    w = xywh[:,2]; h = xywh[:,3]                               # w,h giữ nguyên

    # ---- Bỏ padding letterbox + scale về ảnh gốc ----
    x = (x - dw) / r                                           # Trừ padding rồi chia tỉ lệ
    y = (y - dh) / r
    w = w / r; h = h / r

    # ---- Chặn toạ độ trong khung ảnh gốc ----
    x = np.clip(x, 0, W0-1); y = np.clip(y, 0, H0-1)           # Giới hạn toạ độ trên ảnh gốc
    w = np.clip(w, 0, W0-1); h = np.clip(h, 0, H0-1)

    # ---- Chuẩn bị cho NMS của OpenCV (nhận dạng [x,y,w,h]) ----
    boxes_cv = np.stack([x, y, w, h], axis=1).astype(np.float32).tolist()  # Danh sách hộp float
    scores   = conf.astype(np.float32).tolist()                             # Danh sách điểm tin cậy
    classes  = cls_id.astype(int).tolist()                                  # Danh sách lớp (int)

    idxs = cv.dnn.NMSBoxes(boxes_cv, scores, conf_thres, iou_thres)         # Non-Max Suppression để loại trùng
    if len(idxs) == 0:
        return [], [], []                                                   # Không có phát hiện nào

    idxs = [int(i) for i in np.array(idxs).reshape(-1)]                     # Làm phẳng indices
    boxes  = [list(map(int, boxes_cv[i])) for i in idxs]                    # Lấy hộp giữ lại, ép int để vẽ
    scores = [scores[i] for i in idxs]                                      # Điểm tin cậy tương ứng
    classes = [classes[i] for i in idxs]                                    # ID lớp tương ứng
    return boxes, scores, classes                                           # Trả kết quả cuối

# ===== 6) GIẢI MÃ & VẼ KẾT QUẢ =====
boxes, scores, cls_ids = decode_yolo(outs, conf_thres=0.25, iou_thres=0.45) # Decode + NMS

canvas = img0.copy()                                        # Sao chép ảnh gốc để vẽ đè
if not boxes:                                               # Nếu không có phát hiện
    cv.putText(canvas, "0 detections (thu giam conf_thres?)",  # Viết thông báo lên ảnh
               (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
else:                                                       # Có phát hiện
    for (x,y,w,h), s, c in zip(boxes, scores, cls_ids):    # Lặp từng bbox/score/class
        cv.rectangle(canvas, (x,y), (x+w,y+h), (0,255,0), 2)    # Vẽ khung chữ nhật
        cv.putText(canvas, f"id:{c} {s:.2f}", (x, max(0,y-6)),  # Vẽ nhãn: id lớp + độ tin cậy
                   cv.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

cv.imshow("detections", canvas)                             # Hiển thị ảnh kết quả
cv.waitKey(0); cv.destroyAllWindows()                       # Chờ phím bất kỳ rồi đóng cửa sổ
