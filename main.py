from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever, filter_docs
import logging
import traceback
import urllib.request

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ #
# Ollama connectivity check                                            #
# ------------------------------------------------------------------ #

def check_ollama_running(host: str = "http://localhost:11434") -> bool:
    """Return True if Ollama is reachable, False otherwise."""
    try:
        with urllib.request.urlopen(host, timeout=3):
            return True
    except Exception:
        return False


# ------------------------------------------------------------------ #
# LLM + chain                                                          #
# ------------------------------------------------------------------ #

def initialize_llm(model_name: str = "llama3.2") -> OllamaLLM:
    return OllamaLLM(
        model=model_name,
        temperature=0.7,
        timeout=60,
        keep_alive="5m",
    )


def create_chain(model):
    template = """
You are a movie recommendation expert.

STRICT RULES:
- Only use the provided movie data.
- Do NOT use external knowledge.
- If unsure, say: "Not enough data available."

TASK:
Answer the question using ONLY the movies listed below.

FORMAT:
- Recommended Movies:
  1. <Movie Name> (<Year>) — <Short reason>
  2. <Movie Name> (<Year>) — <Short reason>

- Explanation:
  <Why these movies match the query>

MOVIE DATA:
{movies}

QUESTION:
{question}
"""
    prompt = ChatPromptTemplate.from_template(template)
    return prompt | model


# ------------------------------------------------------------------ #
# Reranking                                                            #
# ------------------------------------------------------------------ #

def _token_overlap(query: str, text: str) -> float:
    """
    Simple token-overlap ratio between the query and document text.
    Returns a value in [0, 1].
    """
    q_tokens = set(query.lower().split())
    d_tokens = set(text.lower().split())
    if not q_tokens:
        return 0.0
    return len(q_tokens & d_tokens) / len(q_tokens)


def rerank_docs(query: str, docs: list, top_k: int = 5) -> list:
    """
    Re-score retrieved docs by token overlap with the query and return
    the top_k highest-scoring ones.
    """
    scored = [
        (_token_overlap(query, doc.page_content), doc)
        for doc in docs
    ]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [doc for _, doc in scored[:top_k]]


# ------------------------------------------------------------------ #
# Display helpers                                                      #
# ------------------------------------------------------------------ #

def format_movies(docs: list) -> str:
    if not docs:
        return "No movies found."
    lines = []
    for i, doc in enumerate(docs, 1):
        meta    = doc.metadata
        title   = meta.get("title", "Unknown")
        year    = meta.get("year", "?")
        genre   = meta.get("genre", "?")
        rating  = meta.get("rating", "?")
        director = meta.get("director", "?")
        lines.append(
            f"{i}. {title} ({year})  |  {genre}  |  ⭐ {rating}  |  Dir: {director}"
        )
    return "\n".join(lines)


# ------------------------------------------------------------------ #
# Main loop                                                            #
# ------------------------------------------------------------------ #

def main():
    # --- Preflight check ---
    if not check_ollama_running():
        print(
            "\n❌  Ollama is not running.\n"
            "    Start it with:  ollama serve\n"
            "    Then re-run this script.\n"
        )
        return

    try:
        model = initialize_llm("llama3.2")
        chain = create_chain(model)
    except Exception as e:
        print(f"\n❌  Failed to initialise LLM: {e}")
        return

    print("\n🎬  Movie Recommendation & Q&A System")
    print("    Type 'q' to quit\n")

    while True:
        try:
            question = input("Ask about movies: ").strip()

            if question.lower() in {"q", "quit", "exit"}:
                print("👋  Goodbye!")
                break

            if not question:
                print("⚠️   Please enter a question.")
                continue

            logger.info(f"Query: {question}")

            # Retrieve → rerank → filter
            raw_docs  = retriever.invoke(question)
            reranked  = rerank_docs(question, raw_docs, top_k=5)
            final_docs = filter_docs(reranked)

            logger.info(f"Using {len(final_docs)} doc(s) after rerank + filter")
            for d in final_docs:
                logger.info(f"  → {d.metadata.get('title')} (rating={d.metadata.get('rating')})")

            if not final_docs:
                print("🔍  No relevant movies found for your query.")
                continue

            formatted_context = "\n\n".join(d.page_content for d in final_docs)

            result = chain.invoke({
                "movies":   formatted_context,
                "question": question,
            })

            print("\n" + "─" * 50)
            print("📋  Retrieved Movies")
            print("─" * 50)
            print(format_movies(final_docs))

            print("\n" + "─" * 50)
            print("🤖  Answer")
            print("─" * 50)
            print(result)
            print("─" * 50 + "\n")

        except KeyboardInterrupt:
            print("\n👋  Goodbye!")
            break
        except Exception as e:
            logger.error(f"Unexpected error: {e}")
            logger.debug(traceback.format_exc())
            print("⚠️   An error occurred. Please try again.")


if __name__ == "__main__":
    main()
