# HMDB51 Video Action Recognition

Nhận dạng hành động trên HMDB51 với ViT (BasicViT, GRU, LSTM,
DoubleViT), ResNet-50 (mean pooling hoặc GRU) và TSM ResNet50.

## Cấu trúc thư mục

```text
final_project/
├── src/video_action_recognition/
│   ├── config.py                 # Cấu hình và đường dẫn từ gốc dự án
│   ├── data/
│   │   ├── dataset.py            # Dataset, lấy mẫu frame, augmentation
│   │   └── resnet_transforms.py  # Augmentation clip và preprocessing V2
│   ├── models/
│   │   ├── vit.py                # ViT và các biến thể temporal
│   │   ├── resnet.py             # ResNetMeanPool, ResNetGRU, frame encoder
│   │   └── tsm_resnet50.py       # Temporal Shift + ResNet50
│   └── training/
│       ├── train_vit.py          # Huấn luyện ViT-GRU
│       ├── train_vit_2.py        # Bản có early stopping, history và test
│       ├── train_resnet.py       # Chọn meanpool/GRU, freeze/fine-tune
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
├── tests/test_resnet.py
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

## ResNet-50: mean pooling và GRU

Hai model mới dùng `ResNet50_Weights.IMAGENET1K_V2`, bỏ lớp `fc` để
lấy embedding 2.048 chiều sau global average pooling cho từng frame:

```text
ResNetMeanPool: [B,T,3,H,W] → [B,T,2048] → mean(T) → dropout → Linear(2048,51)
ResNetGRU:      [B,T,3,H,W] → [B,T,2048] → GRU → hidden cuối → dropout → Linear(768,51)
```

Từ thư mục gốc, trong môi trường đã có PyTorch, torchvision, NumPy,
Pillow, Matplotlib và tqdm (training ResNet không cần timm):

```bash
# Baseline: đóng băng backbone, chỉ huấn luyện head.
PYTHONPATH=src python3 -m video_action_recognition.training.train_resnet --model meanpool
PYTHONPATH=src python3 -m video_action_recognition.training.train_resnet --model gru

# Warm-up head 5 epoch, sau đó fine-tune layer4 trong cùng lần chạy.
PYTHONPATH=src python3 -m video_action_recognition.training.train_resnet \
  --model gru --backbone-mode layer4 --freeze-epochs 5 --epochs 20 \
  --lr 1e-4 --backbone-lr 1e-5

# Tùy chọn projection 2048 → 768 trước GRU.
PYTHONPATH=src python3 -m video_action_recognition.training.train_resnet \
  --model gru --projection-dim 768
```

Mặc định lấy 16 frame, ảnh 224×224, GRU có 1 layer và hidden size 768.
`--backbone-mode` hỗ trợ `frozen`, `layer4`, `full`. Các stage đóng băng
giữ BatchNorm ở eval ngay cả khi gọi `model.train()`; stage được mở sẽ
cập nhật cả trọng số và BatchNorm. Validation/test dùng resize và center
crop theo weights V2; training dùng cùng crop/flip cho cả clip, chuẩn hóa
ImageNet một lần. Dataset và cách chia nhóm video được dùng lại từ ViT,
truyền đầy đủ `--val-ratio`, `--test-ratio`, `--seed`.

Mỗi lần chạy dùng tên riêng dạng `resnet50_gru_<timestamp>`, hoặc đặt
`--run-name`. Script từ chối ghi đè kết quả cùng tên. Nó lưu checkpoint
tốt nhất theo validation, history JSON, biểu đồ và kết quả test từ
checkpoint tốt nhất. Early stopping mặc định có patience 5; warm-up
hoàn thành trước khi có thể dừng sớm. `--weights none` dành cho kiểm thử
offline hoặc huấn luyện từ đầu; mặc định lần đầu tải pretrained weights
nếu chưa có cache.

Lấy embedding hoặc dùng model trong Python:

```python
import torch
from video_action_recognition.models.resnet import ResNetGRU, ResNetMeanPool

model = ResNetGRU(num_classes=51, backbone_mode="frozen").eval()
# videos đã preprocessing: [B, T, 3, 224, 224]
with torch.no_grad():
    embeddings = model.extract_embeddings(videos)  # [B, T, 2048]
    logits = model(videos)                         # [B, 51]
```

Checkpoint mới là dict có metadata, không phải state dict trực tiếp:

```python
checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
model_cls = {"gru": ResNetGRU, "meanpool": ResNetMeanPool}[checkpoint["model"]]
model = model_cls(**checkpoint["model_kwargs"], weights=None)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
classes = checkpoint["classes"]  # Thứ tự nhãn tương ứng logits
```

Kiểm thử trên CPU, dùng weights ngẫu nhiên để không tải mạng và dữ liệu
tạm để không thay đổi dataset/checkpoint hiện có:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_resnet.py' -v
```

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
