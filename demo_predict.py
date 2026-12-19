"""
demo_predict.py
---------------
Chạy demo dự đoán mức tiêu thụ nhiên liệu (MPG) cho mẫu xe cụ thể
Nhóm 13 – Môn Trí Tuệ Nhân Tạo – HAUI

Cách chạy (dùng khi bảo vệ / vấn đáp):
    python demo_predict.py
"""

import os
import sys
import numpy as np
from sklearn.linear_model  import LinearRegression
from sklearn.ensemble      import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
os.chdir(BASE_DIR)

from src.data_loader import load_data
from src.model       import NeuralNetRegression


def build_feature_vector(cylinders: int, displacement: float, horsepower: float,
                         weight: float, acceleration: float, model_year: int,
                         origin: int) -> np.ndarray:
    """Chuyển thông số 1 chiếc xe sang vector 9 đặc trưng (One-Hot cho origin)."""
    o1 = 1.0 if origin == 1 else 0.0
    o2 = 1.0 if origin == 2 else 0.0
    o3 = 1.0 if origin == 3 else 0.0
    return np.array([[
        cylinders, displacement, horsepower,
        weight, acceleration, model_year,
        o1, o2, o3
    ]], dtype=np.float32)


def main():
    np.random.seed(42)
    print("=" * 60)
    print("  DEMO DỰ ĐOÁN TIÊU THỤ NHIÊN LIỆU (MPG) CHO XE MỚI")
    print("  Nhóm 13 – Môn Trí Tuệ Nhân Tạo – HAUI")
    print("=" * 60)

    X_train, X_test, y_train, y_test, _ = load_data(test_size=0.2, random_state=42)

    # Khởi tạo & huấn luyện nhanh 3 mô hình
    lr_model = LinearRegression().fit(X_train, y_train)
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_train, y_train.ravel())

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train).astype(np.float32)

    np.random.seed(42)
    mlp_model = NeuralNetRegression(n_input=X_train_sc.shape[1], n_hidden=32, lr=0.001, momentum=0.9)
    weights_file = "saved_models/nn_regression_weights.npz"
    if os.path.exists(weights_file):
        mlp_model.load(weights_file)
    else:
        mlp_model.fit(X_train_sc, y_train, epochs=1000, verbose=500)

    # 3 mẫu xe ví dụ thực tế để đối chiếu nhanh
    samples = [
        ("Xe cơ bắp Mỹ (8 xi-lanh, 3504 lbs, đời 70)", 8, 307.0, 130.0, 3504.0, 12.0, 70, 1, 18.0),
        ("Xe Sedan Châu Âu (4 xi-lanh, 2430 lbs, đời 70)", 4, 107.0, 90.0, 2430.0, 14.5, 70, 2, 24.0),
        ("Xe tiết kiệm Nhật Bản (4 xi-lanh, 1985 lbs, đời 80)", 4, 90.0, 48.0, 1985.0, 21.5, 80, 3, 43.1),
    ]

    print("\n▶ KẾT QUẢ DỰ ĐOÁN TRÊN 3 MẪU XE MINH HỌA:")
    print("─" * 74)
    print(f"  {'Mẫu xe':<36} {'Thực tế':>8} {'Linear':>8} {'R.Forest':>9} {'MLP':>8}")
    print("─" * 74)
    for name, cyl, disp, hp, wt, acc, yr, org, actual in samples:
        x = build_feature_vector(cyl, disp, hp, wt, acc, yr, org)
        p_lr  = float(lr_model.predict(x).ravel()[0])
        p_rf  = float(rf_model.predict(x).ravel()[0])
        p_mlp = float(mlp_model.predict(scaler.transform(x).astype(np.float32)).ravel()[0])
        print(f"  {name[:36]:<36} {actual:>8.1f} {p_lr:>8.2f} {p_rf:>9.2f} {p_mlp:>8.2f}")
    print("─" * 74)

    # Chế độ nhập thử từ bàn phím khi giảng viên yêu cầu
    while True:
        ans = input("\nBạn có muốn nhập thông số 1 chiếc xe mới để dự đoán thử? (y/n): ").strip().lower()
        if ans != 'y':
            print("\nKết thúc chương trình demo. Chúc Nhóm 13 bảo vệ tốt!\n")
            break
        try:
            cyl  = int(input("  - Số xi-lanh (cylinders, vd: 4, 6, 8)        : "))
            disp = float(input("  - Dung tích động cơ (displacement, vd: 120)  : "))
            hp   = float(input("  - Mã lực (horsepower, vd: 95)                : "))
            wt   = float(input("  - Trọng lượng lbs (weight, vd: 2500)         : "))
            acc  = float(input("  - Tăng tốc 0-60mph giây (acceleration, vd:15): "))
            yr   = int(input("  - Năm sản xuất 2 số cuối (70 -> 82, vd: 80)  : "))
            org  = int(input("  - Xuất xứ (1 = Mỹ, 2 = Châu Âu, 3 = Nhật)    : "))

            x = build_feature_vector(cyl, disp, hp, wt, acc, yr, org)
            p_lr  = float(lr_model.predict(x).ravel()[0])
            p_rf  = float(rf_model.predict(x).ravel()[0])
            p_mlp = float(mlp_model.predict(scaler.transform(x).astype(np.float32)).ravel()[0])

            print("\n  ✅ KẾT QUẢ DỰ ĐOÁN MỨC TIÊU THỤ NHIÊN LIỆU:")
            print(f"     • Linear Regression : {p_lr:.2f} MPG (~ {235.21 / max(p_lr, 0.1):.2f} Lít/100km)")
            print(f"     • Random Forest     : {p_rf:.2f} MPG (~ {235.21 / max(p_rf, 0.1):.2f} Lít/100km)")
            print(f"     • MLP Regression    : {p_mlp:.2f} MPG (~ {235.21 / max(p_mlp, 0.1):.2f} Lít/100km)")
        except Exception as e:
            print(f"  [LỖI NHẬP LIỆU] Vui lòng nhập đúng định dạng số! ({e})")


if __name__ == "__main__":
    main()
