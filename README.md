# 🛡️ Toxic Comment Detector

A Streamlit-based application that uses a **self-fine-tuned DistilBERT model** to detect toxic comments from YouTube videos or direct text input, with toxic word highlighting.

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red)
![Transformers](https://img.shields.io/badge/Transformers-4.35+-yellow)

## ✨ Features

- 🔍 **Text Analysis** - Analyze any text for toxicity
- 📺 **YouTube Integration** - Fetch and analyze YouTube video comments
- 🎯 **Toxic Word Highlighting** - Highlights potentially toxic words in red
- 📊 **Toxicity Scoring** - Visual meter showing toxicity level
- 👤 **Username Display** - Shows commenter usernames for YouTube analysis
- 🎨 **Modern UI** - Dark theme with glassmorphism effects

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Kaggle (for dataset download)

1. Go to [Kaggle Account Settings](https://www.kaggle.com/settings/account)
2. Click "Create New Token" to download `kaggle.json`
3. Place it in `~/.kaggle/kaggle.json` (Linux/Mac) or `C:\Users\<username>\.kaggle\kaggle.json` (Windows)

### 3. Fine-tune the Model

```bash
python fine_tune.py
```

This will:
- Download the Jigsaw Toxic Comment dataset from Kaggle
- Fine-tune DistilBERT on the dataset (~15-30 min on GPU)
- Save the model to `./model/toxic-detector/`

### 4. Configure YouTube API (Optional)

To analyze YouTube comments:

1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Create a new project and enable **YouTube Data API v3**
3. Create an API key
4. Copy `.env.example` to `.env` and add your key:

```
YOUTUBE_API_KEY=your_api_key_here
```

### 5. Run the App

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

## 📁 Project Structure

```
GenAI_Project/
├── app.py                 # Streamlit web application
├── fine_tune.py           # Model fine-tuning script
├── toxicity_detector.py   # Toxicity detection module
├── youtube_fetcher.py     # YouTube comment fetching
├── styles.css             # Custom UI styles
├── requirements.txt       # Python dependencies
├── .env.example           # Environment variables template
├── data/                  # Training dataset (auto-downloaded)
└── model/                 # Saved fine-tuned model
    └── toxic-detector/
```

## 🔧 Configuration

Edit `fine_tune.py` to customize training:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `EPOCHS` | 3 | Training epochs |
| `BATCH_SIZE` | 16 | Batch size |
| `LEARNING_RATE` | 2e-5 | Learning rate |
| `MAX_LENGTH` | 256 | Max token length |
| `sample_size` | 50000 | Dataset subset size |

## 📖 Usage

### Text Analysis Mode
1. Select "📝 Text Analysis" mode
2. Enter text in the input box
3. Click "🔍 Analyze"
4. View toxicity score and highlighted toxic words

### YouTube Mode
1. Select "📺 YouTube Comments" mode
2. Paste a YouTube video URL
3. Set max comments to analyze
4. Click "🔍 Fetch & Analyze Comments"
5. View sorted results with usernames

## ⚠️ Limitations

- Model accuracy depends on fine-tuning data quality
- May not detect subtle or context-dependent toxicity
- YouTube API has daily quota limits
- Toxic word highlighting uses pattern matching (not 100% accurate)

## 📜 License

MIT License
