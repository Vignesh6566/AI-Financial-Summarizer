# Financial News Summarizer using NLP

## Overview
This project builds an NLP system that summarizes long financial news articles into concise summaries suitable for investors and analysts. The system uses advanced Natural Language Processing (NLP) techniques, particularly Transformer models, to generate high-quality summaries while preserving important financial information.

## Project Structure
```
financial_news_summarizer/
│
├── dataset/                    # Ensure dataset files or references are kept here
├── notebooks/                  
│   └── training.ipynb          # Jupyter Notebook containing EDA, Training Pipeline, and Evaluations
├── models/                     # For saving fine-tuned models
├── results/                    # Evaluations, plots, and other generated outputs
├── app/
│   └── app.py                  # Streamlit web application
├── requirements.txt            # Python dependencies
└── README.md                   # This documentation file
```

## Features
1. **Data Preprocessing**: Removing stopwords, punctuation, Special characters, and noise.
2. **Exploratory Data Analysis**: Visualizing sentence distributions and other metrics using `matplotlib`/`seaborn`.
3. **Summarization Pipeline**: Zero-shot or Fine-tuned implementation sequence leveraging powerful Transformer architectures (T5-small or facebook/bart-large-cnn).
4. **Fine Tuning**: Steps and boilerplate available to further train the models onto financial datasets using Huggingface `Trainer`.
5. **Evaluation**: Computing ROUGE scores (`ROUGE-1`, `ROUGE-2`, `ROUGE-L`) to gauge summary quality against the baseline.
6. **Web Application**: Simple user interface built with Streamlit for copy-pasting an article and generating an on-the-fly summary.

## Installation

Ensure you have Python 3.8+ installed.

1. **Clone the repository** (if not done yet).
2. **Navigate to the root directory**:
   ```bash
   cd "financial_news_summarizer"
   ```
3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Notebooks & Training
The core pipeline lies inside the `notebooks/training.ipynb` file. The process includes:
- Downloading the HuggingFace datasets (`cnn_dailymail` is used for demonstration purposes as specified, but financial subsets can be swapped seamlessly).
- Cleaning and tokenizing text using `nltk` and `transformers`.
- Evaluating summarization output comparing generated vs actual summary.

Open Jupyter or Google Colab and run the cells iteratively.

### 2. Streamlit Application
A simple interactive frontend is available where you can test the pre-trained summarizer.
To run the web app:
```bash
streamlit run app/app.py
```
This will open up a local server (usually on `http://localhost:8501`) inside your browser.

## Technologies Used
* **Transformers & PyTorch**: Core modeling and summarization extraction.
* **NLTK**: Base data manipulation and text cleaning.
* **Pandas**: Structured dataset handling handling.
* **Matplotlib & Seaborn**: Data analysis charting.
* **Evaluate**: Metrics calculation (Rouge).
* **Streamlit**: Demo interface.

## Notes
- To train effectively over huge financial data domains, it is recommended to spin up a GPU instance. By default, `facebook/bart-large-cnn` is used for high-quality summaries, and it can be run on CPU but performs significantly better on GPU. For faster execution on low-end hardware, we also provide an option to use `sshleifer/distilbart-cnn-12-6` within the UI.
