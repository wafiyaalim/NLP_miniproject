import streamlit as st
import fitz  # PyMuPDF
import re
import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration
from transformers import BartTokenizer, BartForConditionalGeneration
import nltk
nltk.download('punkt')
from nltk.tokenize import sent_tokenize

# =========================
# STREAMLIT CONFIG
# =========================
st.set_page_config(page_title="Legal Judgment Summarizer", layout="wide")
st.title("⚖️ Legal Judgment Summarizer")

# =========================
# LOAD MODELS (CPU)
# =========================
@st.cache_resource
def load_models():
    t5_tokenizer = T5Tokenizer.from_pretrained("t5-small")
    t5_model = T5ForConditionalGeneration.from_pretrained("t5-small").to("cpu")
    
    bart_tokenizer = BartTokenizer.from_pretrained("facebook/bart-base")
    bart_model = BartForConditionalGeneration.from_pretrained("facebook/bart-base").to("cpu")
    
    return t5_tokenizer, t5_model, bart_tokenizer, bart_model

t5_tokenizer, t5_model, bart_tokenizer, bart_model = load_models()

# =========================
# TEXT EXTRACTION
# =========================
def extract_text_from_pdf(file):
    doc = fitz.open(stream=file.read(), filetype="pdf")
    return [page.get_text() for page in doc]

def clean_text(text):
    text = re.sub(r'\n+', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'Page \d+', '', text, flags=re.IGNORECASE)
    text = re.sub(r'[^\x00-\x7F]+', '', text)
    return text.strip()

# =========================
# T5 Simplification (light)
# =========================
def t5_simplify(text_chunk):
    input_text = "simplify: " + text_chunk
    input_ids = t5_tokenizer.encode(input_text, return_tensors="pt", max_length=512, truncation=True)
    with torch.no_grad():
        output_ids = t5_model.generate(
            input_ids,
            max_length=150,
            num_beams=1,
            early_stopping=True
        )
    return t5_tokenizer.decode(output_ids[0], skip_special_tokens=True)

# =========================
# BART Summarization
# =========================
def bart_summarize(text_chunk):
    inputs = bart_tokenizer([text_chunk], max_length=1024, truncation=True, return_tensors="pt")
    with torch.no_grad():
        summary_ids = bart_model.generate(
            inputs["input_ids"],
            max_length=512,
            num_beams=1,
            early_stopping=True
        )
    return bart_tokenizer.decode(summary_ids[0], skip_special_tokens=True)

# =========================
# Layman-Friendly Postprocessing
# =========================
def layman_friendly(text):
    replacements = {
        r'petitioners?': 'people filing the case',
        r'respondent': 'the other party',
        r'Court|High Court|Supreme Court': 'the court',
        r'Articles? \d+\(\d+\)?': 'constitutional rules',
        r'statutory rules': 'legal rules',
        r'appellant': 'person appealing',
        r'order|judgment|judgement': 'decision',
        r'injunction': 'court order to stop something',
        r'receiver': 'person managing funds',
        r'written statement': 'response to the case',
        r'deed of partnership': 'official partnership agreement',
        r'legal dispute resolution without court': 'arbitration'
    }
    for pattern, replacement in replacements.items():
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    
    # Remove repeated sentences
    sentences = sent_tokenize(text)
    seen = set()
    final_sentences = []
    for sent in sentences:
        if sent not in seen:
            final_sentences.append(sent)
            seen.add(sent)
    return " ".join(final_sentences)

# =========================
# Sentence-level chunking
# =========================
def chunk_text(text, tokenizer, max_tokens=400):
    sentences = sent_tokenize(text)
    chunks = []
    chunk = ""
    tokens_count = 0
    for sent in sentences:
        tokens = tokenizer.tokenize(sent)
        if tokens_count + len(tokens) > max_tokens:
            chunks.append(chunk.strip())
            chunk = sent
            tokens_count = len(tokens)
        else:
            chunk += " " + sent
            tokens_count += len(tokens)
    if chunk:
        chunks.append(chunk.strip())
    return chunks

# =========================
# STREAMLIT UI
# =========================
uploaded_file = st.file_uploader("📄 Upload a single PDF", type="pdf")

if uploaded_file:
    with st.spinner("📄 Extracting text from PDF..."):
        pages = extract_text_from_pdf(uploaded_file)

    if pages:
        st.success(f"✅ PDF loaded with {len(pages)} pages.")
        full_text = " ".join([clean_text(page) for page in pages])
        
        # Step 1: Light simplification (optional)
        st.info("📝 Simplifying legal text lightly...")
        simplified_chunks = [t5_simplify(chunk) for chunk in chunk_text(full_text, t5_tokenizer)]
        simplified_text = " ".join(simplified_chunks)
        
        # Step 2: Summarize chunks with BART
        st.info("📄 Generating summary...")
        summary_chunks = [bart_summarize(chunk) for chunk in chunk_text(simplified_text, bart_tokenizer)]
        combined_summary = " ".join(summary_chunks)
        
        # Second-level summary for coherence
        final_bart_summary = bart_summarize(combined_summary)
        
        # Step 3: Layman-friendly
        st.info("🧑‍⚖️ Converting to layman-friendly language...")
        final_summary = layman_friendly(final_bart_summary)
        
        # Display & download
        st.subheader("🪄 Layman-Friendly Legal Summary")
        st.text_area("Summary", final_summary, height=300)
        st.download_button( 
            "📥 Download Summary",
            final_summary,
            file_name=f"layman_summary_{uploaded_file.name.replace('.pdf', '.txt')}",
            mime="text/plain"
        )
