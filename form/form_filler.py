#!/usr/bin/env python3
"""
RAG-based PDF Form Filler

Analyzes a PDF form, extracts information from text documents using
regex and TF-IDF similarity, and maps values to form fields.
Outputs a JSON report of the field mappings.
"""

import json
import os
import re
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

import pypdf
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PDF_PATH = Path(__file__).parent / "fillable_form.pdf"
DOCUMENTS_DIR = Path(__file__).parent / "documents"
OUTPUT_JSON = Path(__file__).parent / "field_mapping.json"

# Target form fields identified from the PDF visual content.
# field_id -> (display_name, keywords for matching)
FORM_FIELDS: Dict[str, Tuple[str, List[str]]] = {
    "full_name": ("Full Name", ["full name", "name", "applicant name"]),
    "email": ("Email", ["email", "e-mail", "contact email", "email address"]),
    "address": ("Address", ["address", "current address", "street", "location"]),
    "gender": ("Gender", ["gender", "sex", "male", "female"]),
    "phone_number": ("Phone Number", ["phone", "telephone", "mobile", "contact number"]),
    "newsletter_subscription": ("Newsletter Subscription", ["newsletter", "subscribe", "subscription"]),
    "comments": ("Comments", ["comments", "notes", "additional information"]),
    "terms_agreement": ("Terms and Conditions", ["terms", "agree", "conditions", "consent"]),
}


# ---------------------------------------------------------------------------
# PDF analysis
# ---------------------------------------------------------------------------

def analyze_pdf(pdf_path: Path) -> Dict[str, Any]:
    """Analyze the PDF and return basic metadata plus detected field candidates."""
    reader = pypdf.PdfReader(str(pdf_path))
    fields = reader.get_fields() or {}
    text_fields = reader.get_form_text_fields() or {}

    # Extract all text for context
    full_text = ""
    for page in reader.pages:
        full_text += (page.extract_text() or "") + "\n"

    return {
        "num_pages": len(reader.pages),
        "acroform_fields": list(fields.keys()),
        "text_fields": list(text_fields.keys()),
        "extracted_text": full_text,
        "pdf_name": pdf_path.name,
    }


# ---------------------------------------------------------------------------
# Document loading & extraction
# ---------------------------------------------------------------------------

def load_documents(docs_dir: Path) -> Dict[str, str]:
    """Load all .txt documents and return {stem: content}."""
    documents = {}
    for txt_file in sorted(docs_dir.glob("*.txt")):
        content = txt_file.read_text(encoding="utf-8")
        documents[txt_file.stem] = content
    return documents


def extract_with_regex(documents: Dict[str, str]) -> Dict[str, List[Dict[str, str]]]:
    """
    Use regular expressions to extract candidate key-value pairs from documents.
    Returns {doc_name: [{key, value, context}, ...]}
    """
    patterns = {
        "name": re.compile(r"(?:Full\s+)?Name\s*[:=]\s*(.+)", re.IGNORECASE),
        "email": re.compile(r"E-?mail(?:\s+Address)?\s*[:=]\s*(\S+@\S+)", re.IGNORECASE),
        "phone": re.compile(r"Phone(?:\s+(?:Number|Home|Mobile))?\s*[:=]\s*(\(?\d{3}\)?[\s\-]\d{3}[\s\-]\d{4})", re.IGNORECASE),
        "address": re.compile(r"(?:Current\s+)?Address\s*[:=]\s*(.+)", re.IGNORECASE),
        "gender": re.compile(r"Gender\s*[:=]\s*(\w+)", re.IGNORECASE),
        "dob": re.compile(r"Date\s+of\s+Birth\s*[:=]\s*(.+)", re.IGNORECASE),
        "nationality": re.compile(r"Nationality\s*[:=]\s*(.+)", re.IGNORECASE),
        "employer": re.compile(r"(?:Current\s+)?Employer\s*[:=]\s*(.+)", re.IGNORECASE),
        "position": re.compile(r"(?:Position|Job\s+Title)\s*[:=]\s*(.+)", re.IGNORECASE),
    }

    extracted = {}
    for doc_name, content in documents.items():
        items = []
        for key, pattern in patterns.items():
            for match in pattern.finditer(content):
                value = match.group(1).strip()
                # Grab a short context window
                start = max(0, match.start() - 40)
                end = min(len(content), match.end() + 40)
                context = content[start:end].replace("\n", " ")
                items.append({
                    "key": key,
                    "value": value,
                    "context": context,
                })
        extracted[doc_name] = items
    return extracted


# ---------------------------------------------------------------------------
# TF-IDF matching (RAG retrieval step)
# ---------------------------------------------------------------------------

def build_tfidf_index(documents: Dict[str, str]) -> Tuple[TfidfVectorizer, Any]:
    """Build a TF-IDF vectorizer over document contents."""
    corpus = list(documents.values())
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        min_df=1,
        max_df=0.95,
    )
    tfidf_matrix = vectorizer.fit_transform(corpus)
    return vectorizer, tfidf_matrix


def match_field_to_documents(
    field_id: str,
    field_name: str,
    keywords: List[str],
    documents: Dict[str, str],
    vectorizer: TfidfVectorizer,
    tfidf_matrix,
    extracted: Dict[str, List[Dict[str, str]]],
) -> Optional[Dict[str, Any]]:
    """
    Use TF-IDF cosine similarity + regex extractions to find the best value
    for a given form field.
    """
    query = f"{field_name} {' '.join(keywords)}"
    query_vec = vectorizer.transform([query])
    similarities = cosine_similarity(query_vec, tfidf_matrix).flatten()

    # Rank documents by similarity
    doc_names = list(documents.keys())
    ranked = sorted(zip(doc_names, similarities), key=lambda x: x[1], reverse=True)

    # Prefer regex-extracted values that match the field keywords
    for doc_name, score in ranked:
        for item in extracted.get(doc_name, []):
            key_lower = item["key"].lower()
            value = item["value"]
            # Simple keyword overlap check
            if any(kw in key_lower or kw in value.lower() for kw in keywords):
                return {
                    "field_name": field_name,
                    "value": value,
                    "source": doc_name,
                    "similarity_score": float(score),
                    "extraction_method": "regex+tfidf",
                }

    # Fallback: take the highest-scoring document's best matching snippet
    if ranked and ranked[0][1] > 0.05:
        best_doc, best_score = ranked[0]
        content = documents[best_doc]
        # Try to find a line containing a keyword
        for line in content.splitlines():
            line_lower = line.lower()
            if any(kw in line_lower for kw in keywords) and ":" in line:
                parts = line.split(":", 1)
                if len(parts) == 2:
                    value = parts[1].strip()
                    if value:
                        return {
                            "field_name": field_name,
                            "value": value,
                            "source": best_doc,
                            "similarity_score": float(best_score),
                            "extraction_method": "tfidf_fallback",
                        }

    return None


# ---------------------------------------------------------------------------
# Main RAG pipeline
# ---------------------------------------------------------------------------

def run_rag_pipeline() -> Dict[str, Any]:
    """Execute the full RAG form-filling pipeline and return the report."""
    # 1. Analyze PDF
    pdf_info = analyze_pdf(PDF_PATH)

    # 2. Load documents
    documents = load_documents(DOCUMENTS_DIR)
    total_chars = sum(len(c) for c in documents.values())

    # 3. Regex extraction
    extracted = extract_with_regex(documents)

    # 4. TF-IDF index
    vectorizer, tfidf_matrix = build_tfidf_index(documents)

    # 5. Map each form field
    mapped_fields: Dict[str, Dict[str, Any]] = {}
    unmapped_fields: List[str] = []

    for field_id, (field_name, keywords) in FORM_FIELDS.items():
        match = match_field_to_documents(
            field_id, field_name, keywords,
            documents, vectorizer, tfidf_matrix, extracted,
        )
        if match:
            mapped_fields[field_id] = {
                "field_name": match["field_name"],
                "value": match["value"],
                "source": match["source"],
            }
        else:
            unmapped_fields.append(field_id)

    # 6. Build report
    report = {
        "pdf_file": pdf_info["pdf_name"],
        "mapped_fields": mapped_fields,
        "unmapped_fields": unmapped_fields,
        "total_mapped": len(mapped_fields),
        "total_unmapped": len(unmapped_fields),
        "rag_stats": {
            "documents_processed": len(documents),
            "total_chars_processed": total_chars,
            "retrieval_method": "TF-IDF cosine similarity + regex extraction",
            "num_pdf_pages": pdf_info["num_pages"],
            "acroform_fields_found": len(pdf_info["acroform_fields"]),
        },
    }
    return report


def main() -> None:
    print("Starting RAG-based PDF form filler...")
    report = run_rag_pipeline()

    # Write JSON report
    OUTPUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Report saved to {OUTPUT_JSON}")
    print(f"Mapped {report['total_mapped']} fields, unmapped {report['total_unmapped']}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
