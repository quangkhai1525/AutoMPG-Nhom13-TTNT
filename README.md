# Xây dựng mô hình học máy dự đoán mức tiêu thụ nhiên liệu

**Báo Cáo Thực Nghiệm Học Phần: Trí Tuệ Nhân Tạo**  
**Trường Công nghệ Thông tin và Truyền thông – Đại học Công nghiệp Hà Nội (HaUI)**

- **Giảng viên hướng dẫn:** TS. Dương Thị Hiền Thanh
- **Nhóm – Lớp:** `13 – 20261IT6094001`
- **Bộ dữ liệu:** Auto MPG (*UCI Machine Learning Repository*)

### Thành viên thực hiện (Nhóm 13)
| STT | Họ và tên | Mã sinh viên |
| :-: | :--- | :---: |
| 1 | Nguyễn Quang Khải | `2024604327` |
| 2 | Đỗ Đức Cảnh | `2024603488` |
| 3 | Hoàng Duy Đức | `2024603632` |
| 4 | Phạm Đăng Dũng | `2024609475` |
| 5 | Nguyễn Tuấn Linh | `2024603504` |

---

## 1. Giới thiệu đề tài
Đề tài xây dựng một quy trình xử lý dữ liệu và học máy hoàn chỉnh để dự đoán mức tiêu thụ nhiên liệu (**MPG – Miles Per Gallon**) dựa trên các thông số kỹ thuật của ô tô từ bộ dữ liệu kinh điển **Auto MPG (UCI)** gồm `398` mẫu gốc (`392` mẫu hợp lệ sau khi làm sạch dữ liệu thiếu ở `horsepower`, mã hóa One-Hot cho `origin` tạo thành `9` đặc trưng đầu vào, chia Train/Test tỷ lệ `80/20`).

Dự án triển khai và so sánh hiệu năng giữa **3 mô hình hồi quy**:
1. **Linear Regression** (`scikit-learn`) – Mô hình cơ sở tuyến tính (*Baseline*).
2. **Random Forest Regressor** (`scikit-learn`, `n_estimators=100`, `random_state=42`) – Mô hình học máy tổ hợp (*Ensemble Learning*).
3. **MLP Regression** (**Tự xây dựng từ đầu bằng `NumPy`**) – Mạng nơ-ron truyền thẳng đa tầng:
   - Kiến trúc: `Input (9) → Hidden (32, ReLU, He Initialization) → Output (1, Linear)`
   - Chuẩn hóa đầu vào: `StandardScaler` (chỉ `fit_transform` trên tập Train, `transform` trên tập Test để tránh rò rỉ dữ liệu)
   - Cơ chế tối ưu hóa: Lan truyền ngược (*Backpropagation*) kết hợp **Classical Momentum** ($v_t = \beta v_{t-1} - \alpha g, \; W = W + v_t$ với $\beta = 0.9$, $\alpha = 0.001$, `1000` epochs)
   - Hàm mất mát: **MSE** (*Mean Squared Error*)

---

## 2. Môi trường thực nghiệm & Cấu trúc dự án

### Thư viện sử dụng
| Thư viện / Công cụ | Phiên bản tham chiếu | Vai trò chính |
| :--- | :---: | :--- |
| **Python** | `3.12` | Ngôn ngữ lập trình triển khai thực nghiệm |
| **NumPy** | `2.1.1` | Tính toán ma trận, tự cài đặt MLP (Forward, Backpropagation, Momentum) và các độ đo đánh giá |
| **Pandas** | `2.2.3` | Đọc dữ liệu `auto_mpg.csv`, xử lý giá trị thiếu (`?` → `NaN`, `dropna`) và One-Hot Encoding |
| **Scikit-Learn** | `1.5.2` | Cung cấp `StandardScaler`, `train_test_split`, `LinearRegression`, `RandomForestRegressor` |
| **Matplotlib** | `3.9.2` | Trực quan hóa đường cong hội tụ (`loss_curve.png`) và biểu đồ so sánh 3 mô hình (`prediction_comparison.png`) |

### Cấu trúc thư mục
```text
auto_mpg_final/
├── data/
│   └── auto_mpg.csv                    # Bộ dữ liệu Auto MPG gốc từ UCI (398 mẫu)
├── src/
│   ├── __init__.py
│   ├── data_loader.py                  # Đọc dữ liệu, làm sạch NaN, One-Hot Encoding, chia Train/Test
│   ├── model.py                        # Mạng nơ-ron đa tầng MLP cho hồi quy tự xây bằng NumPy
│   ├── train.py                        # Huấn luyện & đánh giá 3 mô hình (Linear, Random Forest, MLP)
│   └── utils.py                        # Tính chỉ số MAE, MSE, RMSE, R²; vẽ biểu đồ & xuất báo cáo
├── results/
│   ├── metrics_comparison.txt          # Bảng tổng hợp kết quả so sánh hiệu suất 3 mô hình
│   ├── loss_curve.png                  # Biểu đồ đường cong hội tụ hàm mất mát của MLP
│   └── prediction_comparison.png       # Biểu đồ so sánh giá trị MPG dự đoán và thực tế của 3 mô hình
├── saved_models/
│   └── nn_regression_weights.npz       # Bộ trọng số (W1, b1, W2, b2) đã học của mô hình MLP
├── main.py                             # Điểm khởi chạy chính toàn bộ pipeline thực nghiệm
├── demo_predict.py                     # Chương trình chạy demo dự đoán MPG cho mẫu xe mới
└── requirements.txt                    # Danh sách thư viện cần thiết
```

---

## 3. Kết quả thực nghiệm

| Model | MAE | MSE | RMSE | $R^2$ |
| :--- | :---: | :---: | :---: | :---: |
| **Linear Regression** | `2.4620` | `10.6023` | `3.2561` | `0.7923` |
| **Random Forest** | **`1.7171`** | **`5.7160`** | **`2.3908`** | **`0.8880`** |
| **MLP Regression** | `1.8442` | `6.6428` | `2.5774` | `0.8699` |

### Đường cong hội tụ hàm mất mát (Training Loss Curve) của mô hình MLP
![MLP Training Loss Curve](results/loss_curve.png)

### Biểu đồ so sánh giá trị MPG dự đoán và thực tế của 3 mô hình
![Prediction Comparison](results/prediction_comparison.png)

---

## 4. Hướng dẫn cài đặt và chạy chương trình

### Bước 1: Cài đặt thư viện
```bash
pip install -r requirements.txt
```

### Bước 2: Chạy huấn luyện và đánh giá cả 3 mô hình
```bash
python main.py
```

### Bước 3: Chạy demo dự đoán thử cho mẫu xe mới
```bash
python demo_predict.py
```
