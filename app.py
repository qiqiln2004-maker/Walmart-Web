import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --- 1. CONFIG TRANG WEB ---
st.set_page_config(page_title="Dự Báo Doanh Số Walmart", page_icon="🛒")

# --- 2. LOAD MODEL & SCALER ---
# Hàm này giúp cache dữ liệu để web chạy nhanh hơn, không load lại mỗi lần bấm
@st.cache_resource
def load_files():
    try:
        model = joblib.load('walmart_xgb_model.pkl')
        scaler_x = joblib.load('scaler_x.pkl')
        scaler_y = joblib.load('scaler_y.pkl')
        return model, scaler_x, scaler_y
    except FileNotFoundError:
        return None, None, None

model, scaler_x, scaler_y = load_files()

# --- 3. GIAO DIỆN NGƯỜI DÙNG ---
st.title("🛒 Dự Báo Doanh Số Walmart (XGBoost)")

if model is None:
    st.error("LỖI: Không tìm thấy file hệ thống! Bạn cần upload đủ 3 file: .pkl lên cùng thư mục với app.py")
else:
    st.write("Nhập các thông số môi trường để dự báo doanh số tuần tới.")

    # Tạo Form nhập liệu
    # LƯU Ý QUAN TRỌNG: Thứ tự và số lượng biến nhập vào phải KHỚP 100% với lúc bạn train mô hình
    # Nếu file 'Walmart_Final_Selected.csv' của bạn có bao nhiêu cột features, bạn phải tạo bấy nhiêu ô nhập
    
    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            # Bạn có thể điều chỉnh lại label cho khớp với cột dữ liệu của bạn
            f1 = st.number_input("Feature 1 (Ví dụ: Store ID)", value=1.0)
            f3 = st.number_input("Feature 3 (Ví dụ: Temperature)", value=60.0)
            f5 = st.number_input("Feature 5 (Ví dụ: CPI)", value=211.0)
            
        with col2:
            f2 = st.number_input("Feature 2 (Ví dụ: Holiday_Flag 0/1)", value=0.0)
            f4 = st.number_input("Feature 4 (Ví dụ: Fuel_Price)", value=3.5)
            f6 = st.number_input("Feature 6 (Ví dụ: Unemployment)", value=8.0)
        
        # Nếu mô hình bạn có nhiều hơn 6 cột (ví dụ 19 cột như trong code train), 
        # bạn cần thêm f7, f8... cho đủ số lượng.
        # Ở đây tôi tạo thêm input dạng text để bạn nhập chuỗi số còn lại cho tiện nếu quá nhiều cột
        extra_features = st.text_input("Các Feature còn lại (nếu có, nhập cách nhau bởi dấu phẩy):", value="0,0,0,0,0,0,0,0,0,0,0,0,0")

        submit_btn = st.form_submit_button("🚀 Chạy Dự Báo")

    # --- 4. XỬ LÝ KHI BẤM NÚT ---
    if submit_btn:
        try:
            # Gom dữ liệu từ form
            # 1. Lấy 6 features cơ bản
            input_list = [f1, f2, f3, f4, f5, f6]
            
            # 2. Lấy thêm features từ ô text (nếu mô hình train với 19-20 cột)
            if extra_features:
                extras = [float(x.strip()) for x in extra_features.split(',')]
                input_list.extend(extras)
            
            # 3. Chuyển thành mảng 2 chiều
            input_data = np.array([input_list])
            
            # Debug: In ra số lượng features để kiểm tra
            st.write(f"Đang xử lý {input_data.shape[1]} biến đầu vào...")

            # 4. CHUẨN HÓA (Scaling)
            # Dùng scaler_x đã lưu để scale dữ liệu mới nhập
            input_scaled = scaler_x.transform(input_data)

            # 5. DỰ BÁO (Predict)
            pred_scaled = model.predict(input_scaled)

            # 6. GIẢI MÃ KẾT QUẢ (Inverse Transform)
            # Vì lúc train bạn dùng MinMaxScaler -> ravel() -> XGB
            # Nên giờ phải reshape lại mới inverse được
            pred_inv_scale = scaler_y.inverse_transform(pred_scaled.reshape(-1, 1))
            
            # Vì dữ liệu gốc là Log (Weekly_Sales_Log), cần Expm1 để ra tiền thật
            final_prediction = np.expm1(pred_inv_scale)[0][0]

            st.success(f"💎 Doanh số Dự báo: ${final_prediction:,.2f}")
            
        except ValueError as e:
            st.error(f"Lỗi kích thước dữ liệu: {e}")
            st.warning("Gợi ý: Số lượng ô nhập vào đang KHÔNG KHỚP với số cột dữ liệu lúc train mô hình.")
