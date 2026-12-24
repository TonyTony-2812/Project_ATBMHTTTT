# Đánh giá chéo dữ liệu IDS giữa CIC-IDS2017 và CSE-CIC-IDS2018

Mô hình phát hiện xâm nhập mạng có nhận ra các cuộc tấn công khi chuyển sang một bộ dữ liệu khác? Dự án huấn luyện **Random Forest** và **hồi quy logistic** trên từng bộ dữ liệu, sau đó kiểm tra mỗi mô hình trên cả hai bộ. Thí nghiệm cũng so sánh kết quả khi giữ và khi bỏ đặc trưng cổng đích.

Bạn có thể xem ngay [kết quả thực nghiệm](docs/KET_QUA.md), [biểu đồ](docs/figures/) và [báo cáo Word](docs/report/1150080071_NguyenHoangPhuc_11DHCNPM1_CK_45trang.docx).

## 1. Cài đặt

Dùng **Python 3.12** và **PowerShell trên Windows**. Mở PowerShell tại thư mục chứa `README.md`, tạo môi trường ảo và cài các thư viện cần thiết.

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

## 2. Chạy dự án từ đầu

Khi mới tải mã nguồn từ GitHub, bạn cần tạo dữ liệu và mô hình trên máy. Nếu đã có mô hình và tệp CSV mẫu trong `results/`, bạn có thể chuyển thẳng đến [bước chạy demo](#3-chạy-demo).

Trình tải dùng `curl.exe` để tải khoảng 7,12 GB dữ liệu. Nên chuẩn bị ít nhất 15 GB dung lượng trống cho dữ liệu gốc, tệp trung gian và kết quả.

Chạy lần lượt từng lệnh trong PowerShell. Chờ mỗi bước hoàn tất thành công trước khi chạy bước tiếp theo.

```powershell
$py = '.\.venv\Scripts\python.exe'

# Tải dữ liệu của cả hai năm và kiểm tra tệp ZIP năm 2017
& $py -u download.py `
  --url-2017 'https://huggingface.co/datasets/bencorn/CICIDS2017/resolve/main/csvs/MachineLearningCSV.zip' `
  --bytes-2017 235102953 `
  --sha256-2017 c3f26274b36c837ccf28ffd2dbf4582941c30b3ee70a635c6e5b2f87c4727928

# Chuẩn hóa đặc trưng, quy đổi nhãn và lọc dữ liệu trùng
& $py -u prepare.py

# Huấn luyện, đánh giá và tạo tệp CSV mẫu cho demo
& $py -u train.py

# Tổng hợp kết quả và xuất biểu đồ
& $py charts.py
```

Sau khi chạy xong, mở `results/KET_QUA.md` để xem kết quả tổng hợp, `results/summary.csv` để đối chiếu các chỉ số và `results/figures/` để xem biểu đồ.

## 3. Chạy demo

Hai lệnh dưới đây dùng cùng một mẫu lưu lượng năm 2018. Lệnh đầu dùng mô hình học từ năm 2018, lệnh sau dùng mô hình học từ năm 2017.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py demo.py results/2018-11-forest-no_port.joblib results/demo-from-2018.csv --output results/demo-in-domain.csv
& $py demo.py results/2017-11-forest-no_port.joblib results/demo-from-2018.csv --output results/demo-predictions.csv
```

So sánh cùng một dòng trong hai tệp CSV đầu ra. Cột `attack_score` là điểm tấn công, `predicted` là nhãn dự đoán và `expected` là nhãn thực tế. Ví dụ, nếu `expected` là `DDoS` nhưng `predicted` là `Benign`, mô hình đã bỏ sót luồng tấn công đó.

## 4. Kiểm thử

Sau khi cài thư viện, bạn có thể chạy bộ kiểm thử trên dữ liệu nhỏ.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -v
```

Sau khi hoàn thành bước 2 và 3, chạy lệnh sau để kiểm tra dữ liệu, mô hình, các chỉ số và hai tệp demo.

```powershell
.\.venv\Scripts\python.exe -u verify_dt018.py
```
