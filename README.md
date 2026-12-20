# Dự Đoán Mức Tiêu Thụ Nhiên Liệu Ô Tô (Auto MPG Prediction)

**Bài Tập Lớn Học Phần: Trí Tuệ Nhân Tạo – Đại học Công nghiệp Hà Nội (HaUI)**  
**Nhóm thực hiện:** Nhóm 13 (`20261IT6094001`)  
**Giảng viên hướng dẫn:** TS. Dương Thị Hiền Thanh

### Thành viên Nhóm 13
| Họ và tên | Mã sinh viên |
| :--- | :---: |
| Nguyễn Quang Khải | `2024604327` |
| Đỗ Đức Cảnh | `2024603488` |
| Hoàng Duy Đức | `2024603632` |
| Phạm Đăng Dũng | `2024609475` |
| Nguyễn Tuấn Linh | `2024603504` |

---

## 1. Giới thiệu đề tài
Xây dựng pipeline học máy hoàn chỉnh dự đoán mức tiêu thụ nhiên liệu (**MPG – Miles Per Gallon**) dựa trên các thông số kỹ thuật của ô tô từ bộ dữ liệu kinh điển **Auto MPG (UCI Machine Learning Repository)**.

Dự án cài đặt và so sánh hiệu năng giữa **3 mô hình hồi quy**:
1. **Linear Regression** (`scikit-learn`) – Mô hình cơ sở tuyến tính (*Baseline*).
2. **Random Forest Regressor** (`scikit-learn`, `100` cây quyết định) – Mô hình học tổ hợp (*Ensemble Learning*).
3. **MLP Regression** (**Tự cài đặt từ đầu bằng `NumPy`**) – Mạng nơ-ron truyền thẳng đa tầng:
   - Kiến trúc: `Input (9) → Hidden (32, ReLU, He Initialization) → Output (1, Linear)`
   - Tối ưu hóa: Lan truyền ngược (*Backpropagation*) kết hợp **Classical Momentum** ($\beta = 0.9$, $\alpha = 0.001$, $1000$ epochs)
   - Hàm mất mát: **MSE** (*Mean Squared Error*)

---

## 2. Cấu trúc thư mục
```text
auto_mpg_final/
├── data/
│   └── auto_mpg.csv                    # Bộ dữ liệu Auto MPG gốc từ UCI (398 mẫu)
├── src/
│   ├── __init__.py
│   ├── data_loader.py                  # Đọc dữ liệu, xử lý thiếu ('?'), One-Hot Encoding, chia Train/Test
│   ├── model.py                        # Cài đặt mạng nơ-ron MLP hồi quy thuần NumPy
│   ├── train.py                        # Điều phối huấn luyện & chuẩn hóa StandardScaler
│   └── utils.py                        # Tự cài đặt độ đo (MAE, MSE, RMSE, R²) & vẽ biểu đồ
├── results/
│   ├── metrics_comparison.txt          # Bảng tổng hợp các chỉ số đánh giá
│   ├── loss_curve.png                  # Biểu đồ hội tụ MSE Loss của MLP
│   └── prediction_comparison.png       # Biểu đồ phân tán Dự đoán vs Thực tế của 3 mô hình
├── saved_models/
│   └── nn_regression_weights.npz       # Bộ trọng số (W1, b1, W2, b2) đã huấn luyện của MLP
├── main.py                             # Điểm khởi chạy toàn bộ pipeline huấn luyện & đánh giá
├── demo_predict.py                     # Chương trình nhập thông số xe mới để dự đoán MPG trực tiếp
└── requirements.txt                    # Danh sách thư viện Python cần thiết
```

---

## 3. Kết quả thực nghiệm

| Mô hình | MAE | MSE | RMSE | $R^2$ |
| :--- | :---: | :---: | :---: | :---: |
| **Linear Regression** | `2.4620` | `10.6023` | `3.2561` | `0.7923` |
| **Random Forest** | **`1.7171`** | **`5.7160`** | **`2.3908`** | **`0.8880`** |
| **MLP Regression (NumPy)** | `1.7205` | `5.8328` | `2.4151` | `0.8857` |

### Đường cong hội tụ của mạng Nơ-ron (MLP)
![MLP Training Loss Curve](results/loss_curve.png)

### So sánh giá trị Dự đoán và Thực tế của 3 mô hình
![Prediction Comparison](results/prediction_comparison.png)

---

## 4. Hướng dẫn cài đặt và chạy chương trình

### Bước 1: Cài đặt thư viện
Yêu cầu **Python 3.10+**:
```bash
pip install -r requirements.txt
```

### Bước 2: Huấn luyện và xuất báo cáo đánh giá
```bash
python main.py
```

### Bước 3: Chạy demo dự đoán thử cho mẫu xe mới
```bash
python demo_predict.py
```
