import io
import os
import re
import string
from flask import Flask, request, render_template, flash, redirect, url_for

# --- Optional imports we use if available ---
# We import inside functions when needed to avoid hard crashes when a package isn't installed.

# NLTK setup (we try to ensure required data is available)
import nltk

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# spaCy model - try to load, but produce a helpful message if not available
import spacy

try:
    nlp = spacy.load('en_core_web_sm')
except Exception as e:
    # If spaCy model unavailable, set nlp = None and continue; lemmatization will be skipped.
    nlp = None
    print("Warning: spaCy model 'en_core_web_sm' not available. Lemmatization will be skipped.")
    print("To enable full features install the model with: python -m spacy download en_core_web_sm")

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET", "devsecret")  # for flash messages


def extract_text_from_file(file_storage):
    """
    Read text from uploaded file. Supports basic text fallback and best-effort PDF/DOCX extraction
    if PyPDF2 / python-docx are installed. Always reads the file bytes and returns a string.
    """
    filename = (file_storage.filename or "").lower()
    data = file_storage.read()
    # Reset pointer in case caller wants to read again (not strictly required here)
    try:
        file_storage.stream.seek(0)
    except Exception:
        pass

    # PDF
    if filename.endswith(".pdf"):
        try:
            import PyPDF2
            reader = PyPDF2.PdfReader(io.BytesIO(data))
            pages = []
            for p in reader.pages:
                text = p.extract_text()
                if text:
                    pages.append(text)
            return "\n".join(pages)
        except Exception:
            # fallback to best-effort decode
            return data.decode("utf-8", errors="ignore")

    # DOCX
    if filename.endswith(".docx"):
        try:
            import docx
            # python-docx accepts a file-like object
            doc = docx.Document(io.BytesIO(data))
            paragraphs = [p.text for p in doc.paragraphs]
            return "\n".join(paragraphs)
        except Exception:
            return data.decode("utf-8", errors="ignore")

    # Plain text or unknown: attempt decode
    try:
        return data.decode("utf-8")
    except Exception:
        return data.decode("utf-8", errors="ignore")


def clean_text(text):
    """
    Basic cleaning + tokenization + stopword removal + optional lemmatization (spaCy).
    Returns a cleaned string of tokens.
    """
    text = text or ""
    text = text.lower()
    text = re.sub(r'http\S+\s*', ' ', text)
    text = re.sub(r'rt\b|cc\b', ' ', text)
    text = re.sub(r'#\S+', '', text)
    text = re.sub(r'@\S+', ' ', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), ' ', text)
    text = re.sub(r'[^\x00-\x7f]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()

    # tokenize
    try:
        tokens = word_tokenize(text)
    except Exception:
        tokens = text.split()

    # remove stopwords
    stop_words = set(stopwords.words('english'))
    filtered_tokens = [t for t in tokens if t not in stop_words and len(t) > 1]

    # lemmatize using spaCy if available
    if nlp:
        doc = nlp(" ".join(filtered_tokens))
        lemmas = [token.lemma_ for token in doc if token.lemma_ != '-PRON-']
        return " ".join(lemmas)
    else:
        return " ".join(filtered_tokens)


def match_keywords(cleaned_resume, job_keywords):
    """
    Return list of keywords that appear in cleaned_resume.
    Uses token exact match (word boundaries) for more robust matching.
    """
    found = []
    tokens = set(cleaned_resume.split())
    for kw in job_keywords:
        if kw in tokens:
            found.append(kw)
    return found


def identify_missing_skills(cleaned_resume, job_keywords):
    matched = set(match_keywords(cleaned_resume, job_keywords))
    return [k for k in job_keywords if k not in matched]


def generate_suggestions(cleaned_resume, job_keywords):
    suggestions = []
    matched = match_keywords(cleaned_resume, job_keywords)
    missing = identify_missing_skills(cleaned_resume, job_keywords)

    if matched:
        suggestions.append(
            "Highlight or re-order your resume to emphasize these keywords that match the job description: "
            + ", ".join(sorted(matched))
            + "."
        )
    else:
        suggestions.append("Consider adding relevant keywords from the job description to increase match.")

    if missing:
        suggestions.append(
            "Skills/keywords in the job description not found in your resume: "
            + ", ".join(sorted(missing))
            + "."
        )
        suggestions.append("If you have experience related to these skills, add short quantified bullets showing results.")
        suggestions.append("If you lack them, consider quick training, projects, or certifications you can list.")
    return suggestions


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/optimize", methods=["POST"])
def optimize_resume():
    if "resume_file" not in request.files or request.files["resume_file"].filename == "":
        flash("Please upload your resume file.")
        return redirect(url_for("index"))

    resume_file = request.files["resume_file"]
    job_text = request.form.get("job_description_text", "").strip()

    if not job_text:
        flash("Please paste the job description text.")
        return redirect(url_for("index"))

    # Extract text
    resume_text = extract_text_from_file(resume_file)

    # Clean
    cleaned_resume = clean_text(resume_text)
    cleaned_job = clean_text(job_text)

    # Build job keywords (unique tokens from cleaned job description)
    job_keywords = sorted(list(set([tok for tok in cleaned_job.split() if tok.strip()])))
    sw = set(stopwords.words('english'))
    job_keywords = [k for k in job_keywords if k not in sw]

    suggestions = generate_suggestions(cleaned_resume, job_keywords)

    formatted_suggestions = "<h2>Resume Optimization Suggestions:</h2><ul>"
    for s in suggestions:
        formatted_suggestions += f"<li>{s}</li>"
    formatted_suggestions += "</ul>"

    matched = match_keywords(cleaned_resume, job_keywords)
    missing = identify_missing_skills(cleaned_resume, job_keywords)

    summary_html = "<h3>Summary</h3>"
    summary_html += f"<p><strong>Found keywords:</strong> {', '.join(matched) or 'None'}</p>"
    summary_html += f"<p><strong>Missing keywords:</strong> {', '.join(missing) or 'None'}</p>"

    return render_template("results.html", formatted_suggestions=formatted_suggestions, summary_html=summary_html)


if __name__ == "__main__":
    # Run locally
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
