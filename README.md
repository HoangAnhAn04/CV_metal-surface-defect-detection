# Xây dựng hệ thống nhận diện và phân loại lỗi bề mặt thép cán nóng bằng mạng nơ-ron tích chập

- Sinh viên: An Hoàng Anh — MSV: 223332813
- Môn học: Thị giác máy trong công nghiệp và giao thông
- Mô hình: SimpleCNN tự xây, ResNet18 và MobileNetV3-Small.

## Mục lục

- [1. Cài đặt môi trường](#cai-dat)
- [2. Chạy ứng dụng](#chay-ung-dung)
- [3. Chuẩn bị dữ liệu (tùy chọn)](#du-lieu)
- [4. Huấn luyện (tùy chọn)](#huan-luyen)
- [5. Đánh giá và tổng hợp kết quả](#danh-gia)
- [6. Cấu trúc thư mục](#cau-truc)
- [7. Xử lý lỗi thường gặp](#xu-ly-loi)

<a id="cai-dat"></a>
## 1. Cài đặt môi trường

Yêu cầu: Windows, Python 3.11, webcam (nếu sử dụng camera). Khuyến nghị GPU NVIDIA; có thể chạy bằng CPU.

Mở PowerShell tại thư mục gốc dự án (chứa `src/` và `requirements.txt`):

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

Cài PyTorch và Torchvision theo **một** trong hai cách:

**GPU NVIDIA (CUDA 12.6, nếu driver tương thích):**

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

**CPU:**

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Cài các thư viện còn lại và kiểm tra CUDA:

```powershell
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Kết quả `True` nghĩa là CUDA khả dụng. Mỗi lần mở terminal mới, kích hoạt lại `.venv`.

<a id="chay-ung-dung"></a>
## 2. Chạy ứng dụng

Nếu đã có checkpoint `.pt` trong `models/`, không cần chia dữ liệu hoặc huấn luyện lại.

```powershell
python src\app.py
```

| Chức năng | Cách sử dụng |
| --- | --- |
| Chọn ảnh | Nhận diện một ảnh JPG, JPEG, PNG hoặc BMP |
| Chọn thư mục | Duyệt ảnh bằng nút Trước / Sau |
| Mô hình | Chọn một trong 6 cấu hình; mặc định `resnet18_strong` |
| Ngưỡng | Điều chỉnh ngưỡng tin cậy, mặc định 0,90 |
| Webcam | Bật camera, đưa ảnh mẫu vào khung vàng |
| Lưu kết quả | Lưu ảnh vào `results/screens/` |
| Lưu ROI webcam | Chọn nhãn thật rồi bấm nút lưu hoặc F2; ảnh lưu vào `data/processed/webcam_demo/` |

Màu xanh: đạt ngưỡng tin cậy. Màu cam: không chắc chắn. Hệ thống chỉ phân loại 6 loại lỗi, không định vị lỗi hoặc xác định thép không có lỗi.

**Chạy bằng dòng lệnh:**

```powershell
python src\infer.py --source data\processed\test --model resnet18_strong
python src\infer.py --source data\processed\test\xuoc --model cnn_strong --threshold 0.9 --show
```

Kết quả lưu tại `results/predictions/`. Với `--show`, nhấn `q` để thoát.

<a id="du-lieu"></a>
## 3. Chuẩn bị dữ liệu (tùy chọn)

Nếu đã có `data/processed/train`, `val`, `test`, bỏ qua mục này.

Tải [NEU-DET trên Kaggle](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database) ([nguồn NEU](https://faculty.neu.edu.cn/songkc/en/zdylm/263270/list/index.htm)). Giải nén để có cấu trúc:

```text
data/NEU-DET/
├── train/
│   ├── images/<nhãn gốc>/
│   └── annotations/
└── validation/
    ├── images/<nhãn gốc>/
    └── annotations/
```

```powershell
python src\inspect_data.py
python src\check_duplicates.py
python src\split_data.py
python src\check_leakage.py
```

`split_data.py` tạo lại các thư mục train, val, test; sao lưu trước nếu đã có dữ liệu. Sau khi loại ảnh trùng, dữ liệu gồm 1259 ảnh train, 270 ảnh val và 270 ảnh test.

| Nhãn gốc | Thư mục sau xử lý |
| --- | --- |
| crazing | nut_ran |
| inclusion | tap_chat |
| patches | vet_loang |
| pitted_surface | ro_mat |
| rolled-in_scale | vay_can |
| scratches | xuoc |

Tập webcam thực nghiệm gồm 120 ảnh ROI chụp từ ảnh NEU hiển thị trên điện thoại, lưu tại `data/processed/webcam/<nhãn>/`. Không trộn ảnh mới từ `webcam_demo` vào tập này.

<a id="huan-luyen"></a>
## 4. Huấn luyện (tùy chọn)

Các lệnh dưới đây huấn luyện 6 cấu hình. Checkpoint và lịch sử trùng tên có thể bị ghi đè; sao lưu trước khi chạy lại. Lần đầu dùng `--pretrained` cần Internet.

```powershell
python src\train.py --arch cnn --name cnn_noaug --aug none
python src\train.py --arch cnn --name cnn_baseline --aug basic
python src\train.py --arch cnn --name cnn_strong --aug strong
python src\train.py --arch resnet18 --pretrained --name resnet18_ft --lr 3e-4 --epochs 25 --aug basic
python src\train.py --arch resnet18 --pretrained --name resnet18_strong --lr 3e-4 --epochs 25 --aug strong
python src\train.py --arch mobilenet_v3_small --pretrained --name mobilenetv3_strong --epochs 25 --batch 32 --lr 3e-4 --wd 1e-4 --img-size 200 --aug strong --dropout 0.3 --label-smoothing 0.0 --patience 10 --workers 2
```

Trọng số lưu tại `models/`, lịch sử và biểu đồ tại `results/`. Xem tham số bằng `python src\train.py --help`; cấu hình từng lần huấn luyện nằm trong `results/<model>_summary.json`.

<a id="danh-gia"></a>
## 5. Đánh giá và tổng hợp kết quả

Chạy các lệnh dưới đây nếu muốn đánh giá lại. Cần có đầy đủ checkpoint và tập dữ liệu tương ứng; kết quả cũ cùng tên có thể bị ghi đè.

```powershell
$models = @("cnn_noaug", "cnn_baseline", "cnn_strong", "resnet18_ft", "resnet18_strong", "mobilenetv3_strong")

python src\evaluate.py --models $models --split test --perturb none
python src\evaluate.py --models $models --split webcam --perturb none

foreach ($p in @("none", "blur", "noise", "dark", "bright", "lowcontrast")) {
    python src\evaluate.py --models $models --split val --perturb $p
    if ($LASTEXITCODE -ne 0) { break }
}

python src\benchmark.py
python src\threshold_analysis.py
python src\summarize.py
```

Kết quả Test lưu tại `results/`; Webcam và độ bền tại `results/robustness/`. Các bảng CSV và biểu đồ tổng hợp nằm trong `results/summary/`.

<a id="cau-truc"></a>
## 6. Cấu trúc thư mục

```text
Cuoi_Ky/
├── data/
│   ├── NEU-DET/
│   └── processed/
│       ├── train/
│       ├── val/
│       ├── test/
│       ├── webcam/
│       └── webcam_demo/
├── models/                 # Checkpoint .pt
├── results/                # Kết quả thực nghiệm
│   ├── robustness/
│   ├── summary/
│   ├── predictions/
│   └── screens/
├── src/                    # Mã nguồn Python
├── requirements.txt
└── README.md
```

<a id="xu-ly-loi"></a>
## 7. Xử lý lỗi thường gặp

| Lỗi | Cách xử lý |
| --- | --- |
| PowerShell chặn kích hoạt môi trường | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` rồi kích hoạt lại `.venv` |
| Thiếu thư viện | `python -m pip install -r requirements.txt`; cài PyTorch theo mục 1 |
| CUDA không khả dụng | Kiểm tra driver NVIDIA và bản PyTorch; có thể chạy CPU |
| CUDA hết bộ nhớ khi train | Giảm batch bằng `--batch 16` |
| DataLoader lỗi trên Windows | Thêm `--workers 0` khi huấn luyện |
| Không mở được webcam | Đóng OBS hoặc ứng dụng đang sử dụng camera |
| Thiếu checkpoint | Kiểm tra thư mục `models/` hoặc huấn luyện theo mục 4 |
| Lỗi font tiếng Việt | Kiểm tra font Arial hoặc DejaVu Sans |
