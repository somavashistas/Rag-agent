from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever
import logging
import traceback

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def initialize_llm(model_name: str = "llama3.2"):
    return OllamaLLM(
        model=model_name,
        temperature=0.7,
        timeout=60,
        keep_alive="5m"
    )

def create_chain(model):
    template = """
You are a movie expert.

ONLY use the provided movie data to answer the question.
DO NOT use any external knowledge.

Movie data:
{movies}

Question:
{question}

Instructions:
- Recommend only movies from the provided data
- Do not add any new movies
- If not enough data, say: "Not enough data available"

Answer:
"""

    prompt = ChatPromptTemplate.from_template(template)
    return prompt | model

def format_movies(docs):
    if not docs:
        return "No movies found."

    formatted = []
    for i, doc in enumerate(docs, 1):
        formatted.append(f"\nMovie {i}:\n{doc.page_content}")

    return "\n".join(formatted)

def main():
    try:
        model = initialize_llm("llama3.2")
        chain = create_chain(model)

        print("\n🎬 Movie Recommendation & Q&A System")
        print("Type 'q' to quit\n")

        while True:
            try:
                question = input("\nAsk about movies: ").strip()

                if question.lower() == 'q':
                    break

                if not question:
                    print("Enter a valid question.")
                    continue

                logger.info(f"Question: {question}")

                docs = retriever.invoke(question)

                if not docs:
                    print("No relevant movies found.")
                    continue

                formatted = "\n\n".join([d.page_content for d in docs])

                result = chain.invoke({
                    "movies": formatted,
                    "question": question
                })

                print("\n=== Retrieved Movies ===")
                print(format_movies(docs))

                print("\n=== Answer ===")
                print(result)

            except Exception as e:
                logger.error(str(e))
                logger.error(traceback.format_exc())
                print("Error occurred.")

    except Exception as e:
        print("Critical error:", str(e))

if __name__ == "__main__":
    main()