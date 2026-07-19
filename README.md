# 🎙️ Whisper RU/EN Fine-Tuning

[![Hugging Face Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Model_Weights-d3vastated%2Fwhisper--small--ru--en--finetuned-FFD21E.svg)](https://huggingface.co/d3vastated/whisper-small-ru-en-finetuned)
[![Hugging Face Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-d3vastated%2FCommon--voice--ru--en-10b981.svg)](https://huggingface.co/datasets/d3vastated/Common-voice-ru-en)
[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)

Этот репозиторий содержит ноутбук и пайплайн для дообучения (fine-tuning) модели `openai/whisper-small` с целью высокоточной двуязычной транскрибации русскоязычных и англоязычных голосовых сообщений и видеокружков.

---

## 📋 Оглавление

- [О проекте](#-о-проекте)
- [Особенности реализации](#-особенности-реализации)
- [Стек технологий](#-стек-технологий)
- [Структура репозитория](#-структура-репозитория)
- [Установка и запуск](#️-установка-и-запуск)
- [Использование](#-использование)
- [Примечания](#-примечания)
- [Авторы](#-авторы)

---

## 🌟 О проекте

Проект направлен на создание качественной двуязычной (RU/EN) модели распознавания речи (ASR). Модель успешно интегрирована и работает в production-среде Telegram-бота (совместный проект):
* **Проект:** [Teamwork TG Bot](https://github.com/KishlakEnjoyer/teamwork-tg-bot)
* **Применение:** Автоматическая транскрибация длинных голосовых сообщений и видео "на лету" для удобного поиска и анализа задач.

---

## ✨ Особенности реализации

- 🧠 **Базовая модель:** `openai/whisper-small` (244 млн параметров).
- 📚 **Датасет:** Выборка из Mozilla Common Voice 24.0. Копия датасета: [d3vastated/Common-voice-ru-en](https://huggingface.co/datasets/d3vastated/Common-voice-ru-en) на Hugging Face.
- 🧹 **Предобработка данных:** Дедупликация, частота дискретизации 16 000 Гц, Mel-спектрограммы (80 каналов) до 30 секунд, объединение через `interleave_datasets`.
- ⚙️ **Методы оптимизации:** Полнопараметрическое дообучение, смешанная точность `BF16`, `gradient_checkpointing=True` для эффективного использования VRAM.
- 📈 **Обучение:** Оптимизатор AdamW, Cosine LR Scheduler, эффективный размер батча 16. Оптимизация по метрике WER.

---

## 🛠 Стек технологий

| Компонент | Технология |
| :--- | :--- |
| **Обучение и Инференс** | PyTorch, Transformers, Hugging Face Datasets |
| **Модель** | Whisper (openai/whisper-small) |
| **Среда разработки** | Jupyter Notebook |

---

## 📂 Структура репозитория

- `Fine-tuning-Whisper.ipynb` — Jupyter Notebook с полным процессом: импорт модулей, загрузка и EDA датасетов, подготовка признаков, кастомный Data Collator, конфигурирование `Seq2SeqTrainer`, мониторинг обучения с помощью красивого кастомного коллбека `TrainingProgressCallback` и тестирование качества транскрипции.
- `README.md` — описание проекта и итоговый отчет.

---

## ⚙️ Установка и запуск

**1. Клонируйте репозиторий**
```bash
git clone https://github.com/N0Nameez/whisper-ru-finetuning.git
cd whisper-ru-finetuning
```

**2. Установите зависимости**
Для запуска ноутбука потребуются библиотеки `transformers`, `datasets`, `torch`, `librosa` и другие (указаны внутри Jupyter Notebook).

---

## 🏃 Использование

Вы можете использовать дообученную модель через библиотеку `transformers`:

```python
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

# Загрузка процессора и модели
model_id = "d3vastated/whisper-small-ru-en-finetuned"
processor = WhisperProcessor.from_pretrained(model_id)
model = WhisperForConditionalGeneration.from_pretrained(model_id)

# Пример инференса
# inputs = processor(audio_array, sampling_rate=16000, return_tensors="pt")
# predicted_ids = model.generate(inputs["input_features"])
# transcription = processor.batch_decode(predicted_ids, skip_special_tokens=True)
```

---

## 📝 Примечания

Модель дообучена на датасете Mozilla Common Voice, специализируется на русском и английском языках. Веса модели доступны на Hugging Face: [d3vastated/whisper-small-ru-en-finetuned](https://huggingface.co/d3vastated/whisper-small-ru-en-finetuned).

---

## 👥 Авторы

**Влад — N0Nameez**  
🔗 Репозиторий: [github.com/N0Nameez/whisper-ru-finetuning](https://github.com/N0Nameez/whisper-ru-finetuning)

[![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/N0Nameez)
[![Telegram](https://img.shields.io/badge/Telegram-2CA5E0?style=for-the-badge&logo=telegram&logoColor=white)](https://t.me/vladeveloper)
[![Email](https://img.shields.io/badge/Email-D14836?style=for-the-badge&logo=gmail&logoColor=white)](mailto:fedenev.vladis@yandex.com)

Если этот проект оказался вам полезен, пожалуйста, поставьте ⭐️ на GitHub! Сделано с ❤️ для IT-сообщества.
