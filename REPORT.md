# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (trọng số COCO, giữ cố định cho mọi vòng; cấu hình `epochs=50`, `imgsz=640`, `batch=8`, `freeze=23`).
- **Số ảnh test và số box theo từng lớp (`car`, `truck`, `pedestrian`):** 30 ảnh (từ 3 đoạn ghi `R04`, `R05`, `R06`), tổng cộng 98 box gồm `car`: 83, `truck`: 6, `pedestrian`: 9.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Dùng `python tools/al.py init --seed 42` để chọn ngẫu nhiên 20 ảnh trải đều qua cả 7 đoạn ghi trong pool (`R01`, `R02`, `R03`, `R07`, `R08`, `R09` mỗi đoạn 3 ảnh; `R10` 2 ảnh), đảm bảo hai ảnh cùng đoạn ghi cách nhau ít nhất 3 giây. Cách chọn này giúp tập train ban đầu (45 box: `car` 33, `truck` 5, `pedestrian` 7) phủ được nhiều bối cảnh ánh sáng và góc đường khác nhau trước khi để model tự chọn ảnh khó.
- **Quy ước tôi tự thêm khi gán nhãn:** Tuân thủ chặt chẽ `docs/GUIDELINE.md` cho cả bộ test và 3 vòng train (ngưỡng chiều cao ≥ 16 px, bỏ rơ-moóc, bỏ nắp capo và phản chiếu kính lái, phân biệt pickup thường là `car` và pickup lắp thùng dụng cụ chuyên dụng như ở `d19_070.jpg` là `truck`). Với dãy xe đỗ xa chồng lấn nhau (như phía bên phải ở `d19_172.jpg`), chỉ gán các xe còn tách rõ hình dạng và đạt ≥ 16 px; phần hòa thành khối ở xa thì bỏ nhất quán ở mọi vòng.

## 2. Kết quả từng phase

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.746 | 0.827 | 0.827 | 0.827 | 0.903 | 0.425 | 0.910 |
| round0 | 20 | 0.854 | 0.908 | 0.806 | 0.854 | 0.939 | 0.785 | 0.837 |
| round1 | 35 | 0.893 | 0.914 | 0.867 | 0.890 | 0.937 | 0.833 | 0.908 |
| round2 | 50 | 0.894 | 0.915 | 0.878 | 0.896 | 0.951 | 0.829 | 0.902 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 43 / 10 / 0 / 4 / 10 | `d19_029.jpg` (uncertainty `0.9092`): ngược sáng đậm, có rơ-moóc khung lưới màu đen ở giữa che xe kéo phía trước (không được gán) và nhiều xe chồng lấn bên trái (pickup trắng, sedan đen, xe tải xa) khiến model sinh box thừa và có độ tin cậy lưng chừng quanh 0,5. |
| round2 | 15 / 15 | 45 / 2 / 1 / 3 / 0 | `d19_172.jpg` (uncertainty `0.6923`): giao lộ nhiều làn với dãy xe đỗ xa chồng lấn bên phải sát ngưỡng 16 px và người đi bộ đứng ngay sát cột đèn giao thông nên model phân vân cả vị trí lẫn sự tồn tại của vật nhỏ. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** Sau 50 ảnh train (`round2`), `mAP50` tăng mạnh từ **0.746** lên **0.894** (+0.148); `Precision` tăng từ 0.827 lên 0.915, `Recall` tăng từ 0.827 lên 0.878 và `F1` tăng từ 0.827 lên 0.896. Theo từng lớp:
  - `car`: AP50 tăng từ **0.903** → **0.951** (+0.048), FP giảm từ 6 xuống 5, FN giảm từ 14 xuống 8.
  - `truck`: AP50 tăng mạnh nhất từ **0.425** → **0.829** (+0.404), nhờ FP giảm mạnh từ 10 (baseline COCO hay nhận nhầm xe bán tải/van thành truck) xuống còn 2.
  - `pedestrian`: AP50 ở baseline đã khá cao (**0.910**), giảm tạm thời ở `round0` (**0.837**) do 20 ảnh đầu chỉ có 7 mẫu người, sau đó hồi phục ở `round1` (**0.908**) và ổn định ở `round2` (**0.902**).
- **Lớp cải thiện nhiều nhất và lớp kém nhất:**
  - **Cải thiện nhiều nhất:** `truck` (+0.404 AP50) vì định nghĩa lớp `truck` của bộ lab khác với COCO (pickup thùng thường được tính là `car`, không phải `truck`). Khi fine-tune trên nhãn theo guideline, model học bỏ các nhận nhầm pickup/van thành `truck` rất nhanh.
  - **Kém nhất ở vòng cuối:** `truck` vẫn có AP50 thấp nhất (**0.829**, `precision = 0.714`, `recall = 0.833`) do số lượng mẫu cực ít (chỉ có 11 box `truck` trong toàn bộ 50 ảnh train và 6 box trên bộ test) và ranh giới hình dạng giữa `car` (pickup/van) với `truck` (pickup thùng chuyên dụng/van thùng kín) rất dễ nhầm.
- **Lỗi theo ID ảnh (model `round2`, ngưỡng `conf ≥ 0.25`):**
  - **Ví dụ nhận nhầm (FP):** `d19_070.jpg` — model dự đoán `car` (`conf = 0.471`, tọa độ `(326, 124, 480, 197)`, trùng `IoU = 0.90` với nhãn test `truck`), đồng thời tạo ra 1 FN cho `truck`. *Giả thuyết:* Đây là xe bán tải màu trắng lắp thùng dụng cụ chuyên dụng có giá thang ở mép phải ảnh; phần đầu cabin giống hệt xe bán tải (`car`) nên model thiên về lớp chiếm đa số (`car`) thay vì `truck` vì số mẫu `truck` dạng này trong tập train quá ít.
  - **Ví dụ bỏ sót (FN):** `d19_266.jpg` — model bỏ sót 2 `pedestrian` (cao 43 px và 31 px) cùng 1 `car` bị che một phần phía sau xe đang mở cốp. *Giả thuyết:* Các người đi bộ đứng sát nhau quanh cốp xe mở, mặc đồ tối màu lẫn vào bóng râm cây và hàng rào, một người đang cúi xuống lấy hành lý (tư thế không điển hình) trong khi tập train mới có 17 box `pedestrian`, nên model không đủ tự tin để vượt ngưỡng 0,25.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0:** Ảnh vòng 0 được chọn trải đều 7 đoạn ghi có mật độ trung bình **2,25 box/ảnh** (45 box / 20 ảnh), nhiều khung cảnh thoáng và dễ. Ngược lại, ảnh model chọn ở `round1` và `round2` có mật độ cao hơn hẳn (**3,80 box/ảnh** ở vòng 1 và **3,40 box/ảnh** ở vòng 2), tập trung vào các đoạn đông xe, ngược sáng, có rơ-moóc, dãy xe chồng lấn và vật nhỏ sát ngưỡng 16 px (như `R07`, `R08`, `R03`). Chất lượng pre-label cũng cải thiện rõ rệt giữa hai vòng: số box phải xóa giảm từ 10 xuống 0 và số box phải chỉnh giảm từ 10 xuống 2.

## 5. Giới hạn

- **Giới hạn của bộ test 30 ảnh từ 3 đoạn ghi:** Số lượng ảnh nhỏ và chỉ thuộc 3 đoạn ghi (`R04`, `R05`, `R06`), đặc biệt lớp `truck` chỉ có 6 box và `pedestrian` chỉ có 9 box. Chỉ cần model đúng hoặc sai thêm 1 box ở hai lớp này là AP50 và mAP50 có thể dao động mạnh (ví dụ 1 box `truck` chiếm tới 16,7% recall). Do đó, chênh lệch nhỏ giữa `round1` (`0.893`) và `round2` (`0.894`) chưa đủ cơ sở thống kê để khẳng định hiệu năng đã bão hòa hoàn toàn hay tổng quát tốt sang điều kiện thời tiết/ban đêm khác.
- **Điểm dừng và hướng làm tiếp nếu có thêm hai giờ:** Tôi dừng ở `round2` (50 ảnh train) vì đã hoàn thành đủ các vòng bắt buộc, các chỉ số chính (`mAP50`, `Precision`, `Recall`, `F1`) đều đạt mức cao nhất và tốc độ tăng `mAP50` giữa `round1` → `round2` đã chậm lại (+0.001). Nếu có thêm 2 giờ, tôi sẽ thực hiện tiếp `round3` (15 ảnh model đã chọn sẵn trong `selections/round3.txt`) và ưu tiên rà soát kỹ các mẫu có `truck` và `pedestrian` bị che khuất/ngược sáng; đồng thời thực hiện thêm một thử nghiệm riêng (tách khỏi bảng so sánh chính) để mở khóa sâu hơn một vài tầng backbone (`freeze < 23`) khi dữ liệu đạt 65+ ảnh nhằm cải thiện khả năng phân biệt `truck` chuyên dụng và nhận diện người trong bóng râm.
