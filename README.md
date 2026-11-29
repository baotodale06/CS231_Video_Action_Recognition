# HMDB51 Video Action Recognition

Nhận dạng hành động trên HMDB51 với ViT (BasicViT, GRU, LSTM,
DoubleViT) và TSM ResNet50.

## Cấu trúc thư mục

```text
final_project/
├── src/video_action_recognition/
│   ├── config.py                 # Cấu hình và đường dẫn từ gốc dự án
│   ├── data/dataset.py            # Dataset, lấy mẫu frame, augmentation
│   ├── models/
│   │   ├── vit.py                # ViT và các biến thể temporal
│   │   └── tsm_resnet50.py       # Temporal Shift + ResNet50
│   └── training/
│       ├── train_vit.py          # Huấn luyện ViT-GRU
│       ├── train_vit_2.py        # Bản có early stopping, history và test
│       └── utils.py              # Pretrained weights, đánh giá, vẽ biểu đồ
├── scripts/
│   ├── extract_hmdb51_frames.py
│   └── convert_video.py
├── notebooks/
│   ├── eda/hmdb51_eda.ipynb
│   ├── experiments/              # Notebook ViT và TSM
│   ├── reference/                # Bản BasicViT gốc dành cho Colab
│   └── archive/                  # EDA phiên bản cũ và .gitignore gốc
├── data/
│   ├── hmdb51/                   # action/video.avi
│   ├── hmdb51_frames/            # action/video/000001.jpg
│   ├── hmdb51_frames_legacy/     # Dữ liệu cũ, giữ riêng để đối chiếu
│   ├── archives/hmdb51.zip
│   ├── hmdb51_frames_manifest.jsonl
│   └── hmdb51_frames_verification.json
├── output/
│   ├── checkpoints/             # .pt
│   ├── figures/                 # .png
│   └── history/                 # .json
├── requirements.txt
└── pyproject.toml
```

## Chạy mã nguồn

Dùng môi trường Python có PyTorch, torchvision, timm, NumPy, Pillow,
Matplotlib và tqdm. `requirements.txt` là bản danh sách phiên bản từ thư
mục dự án cũ, bao gồm các gói CUDA; cần chọn môi trường phù hợp với máy.

Từ thư mục gốc, có thể chạy ngay mà không cài package:

```bash
PYTHONPATH=src python3 -m video_action_recognition.training.train_vit
PYTHONPATH=src python3 -m video_action_recognition.training.train_vit_2
```

Hoặc cài package trong môi trường đã có các thư viện cần thiết:

```bash
python3 -m pip install -e . --no-deps --no-build-isolation
python3 -m video_action_recognition.training.train_vit
```

Điều chỉnh tham số tại `src/video_action_recognition/config.py`.
Đường dẫn dữ liệu và kết quả được tính từ vị trí dự án, không phụ thuộc
thư mục làm việc. Hai bản training cùng ghi `vit_gru_best.pt`; chạy lần
lượt hoặc đổi tên đầu ra khi cần lưu riêng từng thí nghiệm.

## Xử lý video

Cần `ffmpeg` trong PATH. Tách toàn bộ frame, giữ độ phân giải gốc,
JPEG `-q:v 2`, đánh số từ `000001.jpg`:

```bash
python3 scripts/extract_hmdb51_frames.py
python3 scripts/extract_hmdb51_frames.py --workers 4
```

Script dùng manifest để bỏ qua video đã hoàn thành. Mặc định đọc
`data/hmdb51` và ghi `data/hmdb51_frames`; có thể đổi bằng `--source`
và `--destination`. Khi chạy lại, script kiểm tra kích thước/thời gian
sửa video nguồn và số ảnh đã ghi.

Chuyển một video sang MP4:

```bash
python3 scripts/convert_video.py input.avi output.mp4
```

## Notebook và kết quả cũ

Notebook trong `eda/`, `experiments/` và `archive/` có cell thiết lập
đường dẫn cho dữ liệu local. Khởi động Jupyter từ thư mục dự án hoặc
thư mục con của `notebooks/`, chạy cell thiết lập trước. Output đã lưu
trong notebook được giữ lại và phản ánh các lần chạy trước đây.

`reference/Basic_ViT_base_patch16_224.ipynb` giữ nguyên bản Colab với
các đường dẫn Google Drive. Đây là tài liệu tham khảo cho môi trường
Colab; các notebook local dùng cấu hình chung trong `src/`.

Checkpoint hiện có giữ nguyên tên và nội dung, chuyển vào
`output/checkpoints/`. Biểu đồ và lịch sử tương ứng nằm ở `figures/`
và `history/`. Dữ liệu lớn, cache và checkpoint mới được bỏ qua bởi Git.
Ba checkpoint đã có trong lịch sử Git (`basicvit_best.pt`,
`vit_gru_best.pt`, `tsm_resnet50_best.pt`) tiếp tục được theo dõi ở vị
trí mới; biểu đồ và history vẫn hiển thị trong Git.
