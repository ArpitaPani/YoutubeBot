# LangChain YouTube Transcript Project

## 📌 Overview

This project is built to fetch YouTube video transcripts using the `youtube-transcript-api` and process them using LangChain for natural language analysis. The codebase is structured into two files:

* `app.py`: Main Streamlit application for interacting with the pipeline.
* `pipeline.py`: Backend module that handles transcript fetching, text processing, and analysis.

---

## 🔧 Installation steps

1. **Clone the repository:**

```bash
git clone <repository-url>
cd langchainPROJECT
```

2. **Set up a virtual environment (recommended):**

```bash
python -m venv venv
source venv/bin/activate   # On Windows use: venv\Scripts\activate
```

3. **Install dependencies:**

```bash
pip install -r requirements.txt
```

If you don’t have a `requirements.txt` yet, install manually:

```bash
pip install streamlit youtube-transcript-api langchain langchain-community langchain-openai langchain-text-splitters faiss-cpu tiktoken python-dotenv
```

---

## ▶️ Usage

Run the Streamlit app:

```bash
streamlit run app.py
```

Enter a YouTube video URL in the app to fetch and analyze its transcript.

---

## 📂 Project Structure

```
langchainPROJECT/
├── app.py            # Streamlit frontend
├── pipeline.py       # Transcript fetching and processing logic
├── .env              # API keys and environment variables
└── requirements.txt  # Project dependencies
```

---

## ⚙️ Environment Variables

Create a `.env` file in the project root with your keys:

```
OPENAI_API_KEY=your_api_key_here
```

---

## 🛠️ Troubleshooting

* **ModuleNotFoundError: No module named 'youtube\_transcript\_api'**

  * Run: `pip install youtube-transcript-api`
* Ensure you're using the correct Python environment.
