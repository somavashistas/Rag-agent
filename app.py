from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever, filter_docs
import logging
import traceback
import json
import re

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__, static_folder=".")
CORS(app)

# ── LLM setup ─────────────────────────────────────────────────────────────────

def initialize_llm(model_name: str = "llama3.2") -> OllamaLLM:
    return OllamaLLM(model=model_name, temperature=0.3, timeout=60, keep_alive="5m")

def create_chain(model):
    template = 'Return only a JSON object. No markdown. No backticks. No text before or after.\n\nJSON format:\n{{"recommendations":[{{"title":"string","year":"string","reason":"string"}}],"explanation":"string"}}\n\nRules: Use only these movies. Keep reason under 15 words. Keep explanation under 30 words.\n\nMovies:\n{movies}\n\nQuestion: {question}\n\nJSON:'
    prompt = ChatPromptTemplate.from_template(template)
    return prompt | model

model = initialize_llm()
chain  = create_chain(model)

# ── JSON parser with 4-level fallback ─────────────────────────────────────────

def parse_llm_json(raw: str, docs: list) -> dict:
    # Level 1: strip fences, isolate outermost { }
    clean = re.sub(r"```(?:json)?|```", "", raw).strip()
    start = clean.find('{')
    end   = clean.rfind('}')
    if start != -1 and end != -1:
        clean = clean[start:end+1]
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        pass

    # Level 2: fix common LLM mistakes (trailing commas, smart quotes)
    fixed = re.sub(r',\s*([}\]])', r'\1', clean)
    fixed = fixed.replace('\u201c', '"').replace('\u201d', '"')
    fixed = fixed.replace('\u2018', "'").replace('\u2019', "'")
    try:
        return json.loads(fixed)
    except json.JSONDecodeError:
        pass

    # Level 3: regex-extract individual fields
    titles  = re.findall(r'"title"\s*:\s*"([^"]+)"', raw)
    reasons = re.findall(r'"reason"\s*:\s*"([^"]+)"', raw)
    years   = re.findall(r'"year"\s*:\s*"([^"]+)"', raw)
    explain = re.findall(r'"explanation"\s*:\s*"([^"]+)"', raw)
    if titles:
        recs = [{"title": t, "year": years[i] if i < len(years) else "?",
                 "reason": reasons[i] if i < len(reasons) else "Matches your query."}
                for i, t in enumerate(titles)]
        return {"recommendations": recs, "explanation": explain[0] if explain else ""}

    # Level 4: use top docs directly
    logger.warning("All JSON strategies failed — using doc metadata fallback.")
    return {
        "recommendations": [
            {"title": d.metadata.get("title", "Unknown"),
             "year":  d.metadata.get("year", "?"),
             "reason": "Matches your query based on semantic similarity."}
            for d in docs[:3]
        ],
        "explanation": "Results based on semantic search."
    }

# ── Reranking ──────────────────────────────────────────────────────────────────

def _token_overlap(query: str, text: str) -> float:
    q_tokens = set(query.lower().split())
    d_tokens = set(text.lower().split())
    return len(q_tokens & d_tokens) / len(q_tokens) if q_tokens else 0.0

def rerank_docs(query: str, docs: list, top_k: int = 5) -> list:
    scored = [(_token_overlap(query, d.page_content), d) for d in docs]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [d for _, d in scored[:top_k]]

# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory(".", "index.html")

@app.route("/api/recommend", methods=["POST"])
def recommend():
    try:
        body     = request.get_json()
        question = (body.get("question") or "").strip()
        filters  = body.get("filters", {})

        if not question:
            return jsonify({"error": "Question is required"}), 400

        min_rating = float(filters.get("minRating", 7.5))
        raw_docs   = retriever.invoke(question)
        reranked   = rerank_docs(question, raw_docs, top_k=8)
        final_docs = filter_docs(reranked, min_rating=min_rating)

        # Genre filter
        genre_filter = (filters.get("genre") or "").lower()
        if genre_filter:
            gf = [d for d in final_docs if genre_filter in (d.metadata.get("genre") or "").lower()]
            if gf:
                final_docs = gf

        # Year filter
        year_from = filters.get("yearFrom")
        year_to   = filters.get("yearTo")
        if year_from or year_to:
            def in_range(doc):
                try:
                    y = int(doc.metadata.get("year", 0))
                    if year_from and y < int(year_from): return False
                    if year_to   and y > int(year_to):   return False
                    return True
                except Exception:
                    return True
            yf = [d for d in final_docs if in_range(d)]
            if yf:
                final_docs = yf

        if not final_docs:
            return jsonify({"error": "No relevant movies found for your query."}), 404

        formatted_context = "\n\n".join(d.page_content for d in final_docs)
        raw_result = chain.invoke({"movies": formatted_context, "question": question})
        logger.info(f"LLM raw: {raw_result[:300]}")

        parsed  = parse_llm_json(raw_result, final_docs)
        doc_map = {d.metadata.get("title", "").lower(): d for d in final_docs}

        enriched = []
        for rec in parsed.get("recommendations", []):
            title_key = rec.get("title", "").lower()
            doc = doc_map.get(title_key)
            if not doc:  # fuzzy match
                for k, v in doc_map.items():
                    if title_key in k or k in title_key:
                        doc = v; break
            meta = doc.metadata if doc else {}
            enriched.append({
                "title":    rec.get("title"),
                "year":     rec.get("year") or meta.get("year", "?"),
                "reason":   rec.get("reason"),
                "rating":   meta.get("rating", "?"),
                "genre":    meta.get("genre", "?"),
                "director": meta.get("director", "?"),
            })

        return jsonify({
            "recommendations": enriched,
            "explanation":     parsed.get("explanation", ""),
            "total":           len(enriched),
        })

    except Exception as e:
        logger.error(traceback.format_exc())
        return jsonify({"error": str(e)}), 500

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

# ── Entry ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n🎬  RAG Movie Server  →  http://localhost:8080\n")
    app.run(debug=True, port=8080)
