# Pipeline Apriori và Phân cụm cho dataset Online Retail

Mục đích: thực hiện tiền xử lý dữ liệu `online_retail.csv`, khai thác luật kết hợp (Apriori + association rules), sau đó tính chỉ số RFM và phân cụm khách hàng. Kết quả sẽ được lưu vào thư mục `outputs/`.

Hướng dẫn chạy (Windows PowerShell):

1. (Tùy chọn nhưng khuyến nghị) Tạo và kích hoạt virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Nếu PowerShell chặn kích hoạt script, cho phép cho CurrentUser (chỉ làm 1 lần):

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

2. Cài phụ thuộc:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

3. Chạy pipeline:

```powershell
python pipeline_online_retail.py
```

Kết quả (thư mục `outputs/`):
- `association_rules.csv`: danh sách luật kết hợp (antecedents, consequents, support, confidence, lift...)
- `frequent_itemsets.csv`: các itemset có support lớn hơn ngưỡng
- `rfm_clustered.csv`: bảng RFM theo `CustomerID` kèm cột `Cluster`
- `silhouette_scores.png`: biểu đồ silhouette score cho các giá trị k đã thử
- `summary.txt`: tóm tắt ngắn kết quả (số luật, k tốt nhất...)

Ghi chú và tùy biến:
- Nếu gặp lỗi `pip` không được nhận dạng, dùng `python -m pip` hoặc `py -m pip` như trên.
- Nếu muốn chạy Apriori theo `StockCode` thay vì `Description`, chỉnh hàm `create_basket(df, use='Description')` trong `pipeline_online_retail.py` thành `use='StockCode'`.
- Tham số Apriori (ví dụ `min_support`) và dải `k` để thử cho clustering có thể chỉnh trực tiếp trong `pipeline_online_retail.py`.

