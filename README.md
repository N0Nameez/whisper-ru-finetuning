# 🎙️ Whisper RU/EN Fine-Tuning

[![Hugging Face Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Model_Weights-d3vastated%2Fwhisper--small--ru--en--finetuned-FFD21E.svg)](https://huggingface.co/d3vastated/whisper-small-ru-en-finetuned)
[![Hugging Face Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-d3vastated%2FCommon--voice--ru--en-10b981.svg)](https://huggingface.co/datasets/d3vastated/Common-voice-ru-en)
[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)

Этот репозиторий содержит ноутбук и пайплайн для дообучения (fine-tuning) модели `openai/whisper-small` с целью высокоточной двуязычной транскрибации русскоязычных и англоязычных голосовых сообщений и видеокружков.

## 🚀 Production Demo

Модель успешно интегрирована и работает в production-среде Telegram-бота для управления командной работой:
* **Проект:** [Teamwork TG Bot](https://github.com/KishlakEnjoyer/teamwork-tg-bot)
* **Применение:** Автоматическая транскрибация длинных голосовых сообщений и видео "на лету" для удобного поиска и анализа задач.

## 🧠 Особенности реализации

* **Базовая модель:** `openai/whisper-small` (244 млн параметров).
* **Датасет:** Обучение проводилось на выборке из датасета **Mozilla Common Voice 24.0 (от 05.12.2025)** для русского (`ru`) и английского (`en`) языков. Копия датасета размещена на Hugging Face: [d3vastated/Common-voice-ru-en](https://huggingface.co/datasets/d3vastated/Common-voice-ru-en).
* **Предобработка данных:**
  - Дедупликация и очистка текстов (нормализация, удаление лишних символов пунктуации и приведение к нижнему регистру).
  - Приведение аудио к стандартной частоте дискретизации 16 000 Гц (требование архитектуры Whisper).
  - Преобразование в Mel-спектрограммы (80 каналов) с дополнением/обрезкой до 30 секунд.
  - Объединение русскоязычного и англоязычного подмножеств с использованием чередования (`interleave_datasets`) во избежание перекоса модели в сторону одного из языков.
* **Методы оптимизации и параметры обучения:**
  - **Полнопараметрическое дообучение (Full Fine-tuning):** Тюнинг всех 244M параметров модели.
  - **Экономия памяти (VRAM):** Использован режим смешанной точности `BF16` (bfloat16) и включен механизм `gradient_checkpointing=True` для возможности эффективного обучения на пользовательских GPU.
  - **Эффективный батч-сайз:** Базовый размер батча 4 с накоплением градиентов (`gradient_accumulation_steps=4`), что дает эффективный размер батча 16.
  - **Расписание скорости обучения:** Оптимизатор AdamW, Cosine Learning Rate Scheduler со стартовым шагом прогрева (`warmup_steps=500`). Базовая скорость обучения: `1e-5`.
  - **Метрика качества:** Модель оптимизировалась по WER (Word Error Rate). Во время валидации запускался полноценный генеративный инференс (`predict_with_generate=True`, максимальная длина генерации 225 токенов).

## 📂 Структура репозитория

- `Fine-tuning-Whisper.ipynb` — Jupyter Notebook с полным процессом: импорт модулей, загрузка и EDA датасетов, подготовка признаков, кастомный Data Collator, конфигурирование `Seq2SeqTrainer`, мониторинг обучения с помощью красивого кастомного коллбека `TrainingProgressCallback` и тестирование качества транскрипции.

## 💻 Использование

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