# Kết quả thực nghiệm DT018

Trung bình và độ lệch chuẩn của ba seed 11, 22 và 33. Macro-F1 theo họ, FPR và ECE trong bảng đều tính theo phần trăm.

| Train → test | Mô hình | Cổng | Macro-F1 | FPR | ECE |
|---|---|---|---:|---:|---:|
| 2017 → 2017 | forest | Bỏ | 90.49 ± 1.47 | 0.45 ± 0.18 | 1.75 ± 0.05 |
| 2017 → 2017 | forest | Có | 90.46 ± 1.37 | 0.40 ± 0.16 | 1.56 ± 0.04 |
| 2017 → 2017 | logistic | Bỏ | 57.59 ± 1.97 | 5.70 ± 2.04 | 21.85 ± 0.13 |
| 2017 → 2017 | logistic | Có | 70.92 ± 1.21 | 4.15 ± 0.25 | 19.17 ± 0.06 |
| 2017 → 2018 | forest | Bỏ | 15.66 ± 0.25 | 3.58 ± 1.22 | 10.52 ± 0.80 |
| 2017 → 2018 | forest | Có | 16.18 ± 0.31 | 1.43 ± 1.16 | 5.83 ± 2.13 |
| 2017 → 2018 | logistic | Bỏ | 23.85 ± 0.18 | 7.78 ± 2.32 | 28.98 ± 0.44 |
| 2017 → 2018 | logistic | Có | 36.51 ± 6.61 | 5.13 ± 0.39 | 25.22 ± 0.64 |
| 2018 → 2017 | forest | Bỏ | 18.53 ± 0.07 | 0.29 ± 0.06 | 33.63 ± 1.55 |
| 2018 → 2017 | forest | Có | 18.62 ± 0.12 | 0.23 ± 0.04 | 31.68 ± 3.59 |
| 2018 → 2017 | logistic | Bỏ | 35.54 ± 1.23 | 4.25 ± 1.25 | 44.10 ± 0.09 |
| 2018 → 2017 | logistic | Có | 53.05 ± 4.19 | 5.56 ± 0.19 | 43.55 ± 0.24 |
| 2018 → 2018 | forest | Bỏ | 97.75 ± 0.09 | 0.25 ± 0.03 | 24.55 ± 0.25 |
| 2018 → 2018 | forest | Có | 98.11 ± 0.04 | 0.14 ± 0.01 | 24.20 ± 0.24 |
| 2018 → 2018 | logistic | Bỏ | 81.67 ± 2.07 | 2.92 ± 2.94 | 49.22 ± 0.13 |
| 2018 → 2018 | logistic | Có | 85.56 ± 0.24 | 4.33 ± 0.13 | 45.86 ± 0.07 |

## Chuyển miền và ảnh hưởng của cổng

- Random Forest 2017 → 2018. Chênh lệch macro-F1 chéo so với cùng năm là -74.28 điểm phần trăm khi có cổng và -74.82 điểm khi bỏ cổng. Việc bỏ cổng thay đổi mức chênh -0.54 điểm.
- Random Forest 2018 → 2017. Chênh lệch macro-F1 chéo so với cùng năm là -79.49 điểm phần trăm khi có cổng và -79.22 điểm khi bỏ cổng. Việc bỏ cổng thay đổi mức chênh +0.27 điểm.

## Nhãn và chi phí chạy demo

- 2017 → 2018. Có 90,000 luồng test. Khoảng bootstrap 95% của macro-F1 theo họ là 0.152–0.168. Huấn luyện 5.6 giây, dự đoán 0.16 giây, artifact 1.24 MiB.
  - Web bị dự đoán thành Benign ở 16/16 luồng (100.0%).
  - Brute force bị dự đoán thành Benign ở 1,127/1,127 luồng (100.0%).
  - Bot bị dự đoán thành Benign ở 837/837 luồng (100.0%).
- 2018 → 2017. Có 90,000 luồng test. Khoảng bootstrap 95% của macro-F1 theo họ là 0.176–0.201. Huấn luyện 4.9 giây, dự đoán 0.16 giây, artifact 3.61 MiB.
  - Họ Port scan vắng mặt trong train, có 97 luồng test. 0.0% được cảnh báo.
  - Họ Web vắng mặt trong train, có 167 luồng test. 0.0% được cảnh báo.
  - Web bị dự đoán thành Benign ở 167/167 luồng (100.0%).
  - Port scan bị dự đoán thành Benign ở 97/97 luồng (100.0%).
  - DDoS bị dự đoán thành Benign ở 5,156/5,156 luồng (100.0%).

[Bảng chỉ số](figures/01-chi-so.png) · [Hiệu chuẩn](figures/02-hieu-chuan.png) · [Mức suy giảm và seed](figures/05-suy-giam-va-seed.png) · [Thay đổi đặc trưng](figures/06-thay-doi-dac-trung.png)
