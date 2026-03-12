# finbrief_app.py
import html
import time
from typing import Tuple

import torch
import streamlit as st
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# --- Page config ---
st.set_page_config(
    page_title="FinBrief | AI Financial Summarizer",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Monochrome / stylish CSS ---
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');

    :root{
      --bg: #0a0b0c;
      --panel: #0f1113;
      --muted: #9aa0a6;
      --accent: #e6e6e6;
      --card: #141617;
      --glass: rgba(255,255,255,0.02);
      --accent-2: #bdbdbd;
    }
    html, body, [class*="stApp"] {
      background: linear-gradient(180deg, var(--bg), #050505);
      color: var(--accent);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial;
    }
    .block-container {
      padding-top: 1.5rem;
      padding-left: 2rem;
      padding-right: 2rem;
      max-width: 1400px;
    }
    .title {
      font-size: 44px;
      font-weight: 800;
      letter-spacing: -0.02em;
      margin-bottom: 0;
      color: var(--accent);
    }
    .subtitle {
      color: var(--muted);
      margin-top: 0.1rem;
      margin-bottom: 1rem;
    }
    .result-box {
      background: linear-gradient(180deg, rgba(255,255,255,0.02), rgba(255,255,255,0.01));
      border-radius: 12px;
      padding: 20px;
      border: 1px solid rgba(255,255,255,0.03);
      box-shadow: 0 6px 18px rgba(0,0,0,0.6);
      color: var(--accent);
      line-height: 1.6;
      white-space: pre-wrap;
      font-size: 15px;
    }
    .meta {
      color: var(--accent-2);
      font-size: 13px;
    }
    .stButton>button {
      background-color: #1b1d1e;
      color: var(--accent);
      border-radius: 10px;
      height: 44px;
      border: 1px solid rgba(255,255,255,0.03);
      padding: 0.2rem 1rem;
    }
    .stTextInput>div>input, .stTextArea>div>textarea, .stSelectbox>div>div>div {
      background: #0e1011;
      border-radius: 10px;
      border: 1px solid rgba(255,255,255,0.03);
      color: var(--accent);
    }
    .stSidebar .sidebar-content {
      background: linear-gradient(180deg,#0b0c0d,#0f1113);
      border-left: 1px solid rgba(255,255,255,0.02);
    }
    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Sidebar controls ---
with st.sidebar:
    st.markdown("## Settings")
    model_choice = st.selectbox(
        "Model (HF hub)", 
        ("facebook/bart-large-cnn", "sshleifer/distilbart-cnn-12-6", "google/pegasus-xsum"),
        index=0,
        help="Larger models produce fuller summaries; distil models are faster."
    )

    length_option = st.radio(
        "Summary length",
        ("Concise", "Proportional", "Detailed"),
        index=1,
        help="Concise = shorter; Proportional = scaled to input length; Detailed = longer."
    )

    generation_mode = st.radio(
        "Generation mode",
        ("Deterministic (beams)", "Creative (sampling)"),
        index=0,
        help="Deterministic uses beam search (precise). Creative uses sampling (more varied / sometimes longer)."
    )

    st.markdown("---")
    st.caption("Monochrome UI • Token-aware length calculation • GPU aware")

# --- Model loading (cached) ---
@st.cache_resource(show_spinner=False)
def load_tokenizer_and_model(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return tokenizer, model

# --- Token-aware length calculation ---
def calculate_lengths(text: str, strategy: str, tokenizer, model=None) -> Tuple[int, int]:
    """
    Returns (min_new_tokens, max_new_tokens).
    - Uses tokenizer to estimate token_count of input (clipped)
    - Uses explicit min_new_tokens (not min_length) and max_new_tokens
    """
    if not text or not text.strip():
        token_count = 40
    else:
        # Estimate but clip to avoid very large numbers
        enc = tokenizer(text, truncation=True, max_length=8192, add_special_tokens=True)
        token_count = len(enc.get("input_ids", [])) or 40

    # Determine model input capacity hint
    model_cap = None
    if model is not None:
        try:
            model_cap = int(getattr(model.config, "max_position_embeddings", 0) or getattr(tokenizer, "model_max_length", 0))
        except Exception:
            model_cap = None
    if not model_cap:
        try:
            model_cap = int(tokenizer.model_max_length)
        except Exception:
            model_cap = 1024

    # Clip model cap to sane bounds
    model_cap = max(512, min(model_cap, 8192))

    # Strategies -> tuned proportions and absolute floors
    if strategy == "Concise":
        min_new = max(12, int(round(token_count * 0.06)))    # at least ~12
        max_new = max(48, int(round(token_count * 0.16)))    # at least ~48
    elif strategy == "Detailed":
        min_new = max(48, int(round(token_count * 0.18)))    # at least ~48
        max_new = max(160, int(round(token_count * 0.5)))    # at least ~160
    else:  # Proportional
        min_new = max(24, int(round(token_count * 0.12)))    # at least ~24
        max_new = max(80, int(round(token_count * 0.28)))    # at least ~80

    # Allow max up to a safe fraction of model cap
    max_allowed = min(int(model_cap // 2), 2048)
    max_new = min(max_new, max_allowed)

    # Ensure min < max and min >= 1
    min_new = max(1, min(min_new, max_new - 1))
    if max_new <= min_new:
        max_new = min_new + 16

    # Final safety cast
    return int(min_new), int(max_new)


# --- Layout ---
col1, col2 = st.columns([3, 1])
with col1:
    st.markdown("<div class='title'>FinBrief AI</div>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle'>Token-aware financial summarization — concise and professional.</div>", unsafe_allow_html=True)

article_text = st.text_area(
    "Paste financial news, analysis, or a report to summarize",
    height=360,
    placeholder="Example: 'Company X reported Q4 results. Revenue grew 8% YoY ...'",
)

# Option: show example, clear, copy
st.write("")  # spacer
generate = st.button("Generate Summary", type="primary")

if generate:
    if not article_text or not article_text.strip():
        st.warning("Please provide text to summarize.")
    else:
        # Load model/tokenizer
        try:
            with st.spinner(f"Loading model {model_choice}..."):
                tokenizer, model = load_tokenizer_and_model(model_choice)
        except Exception as e:
            st.exception(f"Failed to load model/tokenizer: {e}")
            st.stop()

        # device
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        model.eval()

        # Compute min/max new tokens
        min_new_tokens, max_new_tokens = calculate_lengths(article_text, length_option, tokenizer, model=model)

        # Determine input max length for tokenization (model limit)
        max_input_len = min(
            int(getattr(model.config, "max_position_embeddings", tokenizer.model_max_length or 1024)),
            int(getattr(tokenizer, "model_max_length", 1024))
        )
        max_input_len = max(128, max_input_len)  # ensure sensible floor

        # Tokenize (truncate to model capabilities)
        inputs = tokenizer(
            article_text,
            truncation=True,
            max_length=max_input_len,
            return_tensors="pt",
        )
        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

        # Show token info
        input_token_count = len(tokenizer(article_text, truncation=False)["input_ids"])
        truncated_token_count = input_ids.shape[-1]
        truncated = input_token_count != truncated_token_count

        st.info(
            f"Input tokens: {input_token_count}  •  Using {truncated_token_count} tokens (max {max_input_len})"
            + ( "  •  (truncated)" if truncated else "" )
            + f"\nGen min_new_tokens: {min_new_tokens}  •  max_new_tokens: {max_new_tokens}  •  Device: {device}"
        )

        # Generation parameters tuned
        generation_kwargs = dict(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pad_token_id=(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id),
            eos_token_id=tokenizer.eos_token_id,
            min_new_tokens=min_new_tokens,
            max_new_tokens=max_new_tokens,
            no_repeat_ngram_size=3,
        )

        # Adjust decoding based on mode
        if generation_mode == "Deterministic (beams)":
            generation_kwargs.update(
                num_beams=6,
                length_penalty=1.0,
                early_stopping=False,
                do_sample=False,
            )
        else:  # Creative sampling
            generation_kwargs.update(
                do_sample=True,
                top_p=0.92,
                top_k=50,
                temperature=0.9,
                num_beams=1,
                length_penalty=1.0,
                early_stopping=False,
            )

        # Generate
        summary = ""
        start_time = time.time()
        try:
            with torch.inference_mode():
                generated_ids = model.generate(**generation_kwargs)
            summary = tokenizer.decode(generated_ids[0], skip_special_tokens=True, clean_up_tokenization_spaces=True)
            elapsed = time.time() - start_time
            st.success(f"Summary generated in {elapsed:.2f}s")
        except RuntimeError as e:
            # Common OOM / generation errors
            st.error(f"Generation failed (runtime error): {e}")
            st.stop()
        except Exception as e:
            st.error(f"Generation failed: {e}")
            st.stop()

        # Display result
        safe_summary = html.escape(summary)
        st.markdown("### 📝 Summary")
        st.markdown(f'<div class="result-box">{safe_summary}</div>', unsafe_allow_html=True)

        # Stats
        orig_words = len(article_text.split())
        summary_words = len(summary.split())
        try:
            orig_tokens = len(tokenizer(article_text, truncation=False)["input_ids"])
        except Exception:
            orig_tokens = truncated_token_count
        summary_tokens = len(tokenizer(summary)["input_ids"]) if summary else 0
        reduction_pct = (100 - (summary_words / orig_words * 100)) if orig_words else 0.0

        st.divider()
        s1, s2, s3 = st.columns(3)
        s1.metric("Original (words)", orig_words, delta=None)
        s2.metric("Summary (words)", summary_words, delta=None)
        s3.metric("Reduction", f"{reduction_pct:.1f}%")

        t1, t2 = st.columns(2)
        t1.write(f"Original tokens (estimated): **{orig_tokens}**")
        t2.write(f"Summary tokens: **{summary_tokens}**")

# Footer
st.markdown("---")
st.caption("© FinBrief AI — Token-aware summarization • Monochrome UI")
