# 🇻🇳 Qwen2-0.5B Vietnamese Finance — Domain-Adaptive Pre-training

> Mô hình ngôn ngữ nhỏ gọn được pre-train thêm trên dữ liệu báo tài chính Việt Nam, giúp model hiểu sâu hơn về ngôn ngữ và kiến thức tài chính trong nước.

---

## 📌 Giới thiệu

Dự án thực hiện **Domain-Adaptive Pre-training** trên mô hình `Qwen/Qwen2-0.5B` bằng cách tiếp tục huấn luyện trên tập dữ liệu tin tức tài chính Việt Nam (2015–2024).

Mục tiêu:
- Model học thêm từ vựng, văn phong báo tài chính Việt Nam
- Cải thiện khả năng sinh văn bản đúng domain so với model gốc
- Làm nền tảng cho các bước fine-tuning Q&A tài chính về sau

---

## 🤗 Model trên Hugging Face

👉 [LongTyrant/qwen2-vietnamese-finance](https://huggingface.co/LongTyrant/qwen2-vietnamese-finance)

---

## 📊 Dữ liệu huấn luyện

| Thông tin | Chi tiết |
|-----------|---------|
| Nguồn | [Vietnamese Financial News 2015–2024](https://www.kaggle.com/datasets/tiamatt/vietnamese-financial-news-2015-2024) |
| Số lượng | 20.000 bài báo |
| Lọc | Chỉ giữ bài có `word_count >= 150` |
| Format | Plain text (không cần Q&A) |
| Packing | Block size 256 tokens |

---

## ⚙️ Cấu hình huấn luyện

| Tham số | Giá trị | Lý do |
|---------|---------|-------|
| `base_model` | Qwen/Qwen2-0.5B | Model nhỏ, phù hợp GPU giới hạn |
| `learning_rate` | 2e-5 | Nhỏ để tránh làm hỏng kiến thức gốc |
| `weight_decay` | 0.01 | Regularization cơ bản |
| `max_steps` | 300 | Giới hạn thời gian train ~2-3 tiếng |
| `per_device_train_batch_size` | 1 | Giới hạn VRAM T4 (14.5GB) |
| `gradient_accumulation_steps` | 8 | Bù cho batch size nhỏ |
| `gradient_checkpointing` | True | Tiết kiệm VRAM |
| `bf16` | True | Tăng tốc trên T4 |
| `optim` | adamw_8bit | Tiết kiệm ~1-2GB VRAM |
| GPU | Tesla T4 (Google Colab) | — |

---

## 📉 Quá trình tối ưu

Loss giảm từ **~2.33 → ~2.15** sau 300 steps, cho thấy model đã học được domain tài chính.

![Loss Curve](loss_curve.png)

---

## 🔍 So sánh output trước và sau train

**Prompt:** `Thị trường chứng khoán Việt Nam trong giai đoạn 2023 có đặc điểm là`

**Model gốc (chưa train):**
```
khả năng tăng trưởng kinh tế cao, bấy lâu nay là doanh thu và thu nhập tăng nhanh.
Điều này đã tạo nên môi trường thuận lợi cho các doanh nghiệp và nhà đầu tư có khả
năng phát triển kinh tế. Theo dự báo của các chuyên gia phân tích, ngành chứng khoán
sẽ tiếp tục là một trong những lĩnh vực kinh tế...
```

**Model đã train:**
```
hội nhập toàn cầu và phát triển bền vững, nhưng hiện tỷ trọng thị trường Việt Nam
thuộc nhóm quốc gia chịu ảnh hưởng của lạm phát cao và các vấn đề về tài chính,
xã hội vẫn tiếp tục diễn biến phức tạp. Hiện tại, thị trường chứng khoán Việt Nam
đang là nơi tập trung công tác kiểm soát lạm phát, chủ động tìm...
```

Model đã train sử dụng **ngôn ngữ báo tài chính chuyên ngành** rõ ràng hơn so với model gốc.

---

## 🚀 Cách sử dụng

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

tokenizer = AutoTokenizer.from_pretrained("LongTyrant/qwen2-vietnamese-finance")
model = AutoModelForCausalLM.from_pretrained(
    "LongTyrant/qwen2-vietnamese-finance",
    dtype=torch.bfloat16,
    device_map="auto"
)

prompt = "Thị trường chứng khoán Việt Nam"
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
outputs = model.generate(**inputs, max_new_tokens=100, do_sample=True, temperature=0.7)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

---

## 📁 Cấu trúc repo

```
📁 qwen2-vietnamese-finance-pretrain
├── pre_training.ipynb    # Toàn bộ pipeline: data → train → evaluate
├── loss_curve.png        # Biểu đồ loss trong quá trình train
├── requirements.txt      # Thư viện cần cài
└── README.md
```

---

## 📦 Cài đặt

```bash
pip install transformers datasets torch bitsandbytes
```

---

## 🗺️ Roadmap

- [x] Domain-Adaptive Pre-training
- [ ] Fine-tuning với dữ liệu Q&A tài chính
- [ ] Xây dựng chatbot tư vấn tài chính Việt Nam

---

## 📄 License

Apache 2.0 — dựa trên [Qwen2-0.5B](https://huggingface.co/Qwen/Qwen2-0.5B) của Alibaba.
