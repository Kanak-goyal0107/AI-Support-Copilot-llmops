import json
import os
import sys
from pathlib import Path

import pytest
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from ragas import EvaluationDataset, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

from rag import EMBEDDING_MODEL, create_vector_store, retieve_documents  # noqa: E402

DATASET_PATH = Path(__file__).resolve().parent / "eval_dataset.json"


def _get_llm() -> ChatGoogleGenerativeAI:
    api_key = os.getenv("GEMINI_API") or os.getenv("GEMINI_API_KEY")
    model = os.getenv("GEMINI_MODEL") or "gemini-2.5-flash"
    assert api_key, "Set GEMINI_API or GEMINI_API_KEY in .env"
    return ChatGoogleGenerativeAI(model=model, google_api_key=api_key, temperature=0)


def _generate_answer(llm: ChatGoogleGenerativeAI, question: str, contexts: list[str]) -> str:
    joined_context = "\n\n---\n\n".join(contexts)
    response = llm.invoke(
        [
            SystemMessage(
                content=(
                    "Answer using ONLY the provided policy context. "
                    "If the context does not contain the answer, state that clearly."
                )
            ),
            HumanMessage(content=f"Context:\n{joined_context}\n\nQuestion:\n{question}"),
        ]
    )
    return response.content if isinstance(response.content, str) else str(response.content)


@pytest.fixture(scope="module")
def vector_store():
    return create_vector_store()


def test_rag_evaluation(vector_store):
    with DATASET_PATH.open("r", encoding="utf-8") as f:
        items = json.load(f)

    assert isinstance(items, list) and len(items) > 0, "eval_dataset.json must have at least 1 item"

    llm = _get_llm()
    rows = []

    for item in items:
        question = item["user_input"]
        reference = item["reference"]

        docs = retieve_documents(vector_store, question, top_k=3)
        contexts = [doc.page_content for doc in docs]
        answer = _generate_answer(llm, question, contexts)

        rows.append(
            {
                "user_input": question,
                "response": answer,
                "retrieved_contexts": contexts,
                "reference": reference,
            }
        )

    dataset = EvaluationDataset.from_list(rows)
    result = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=LangchainLLMWrapper(llm),
        embeddings=LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)),
    )

    df = result.to_pandas()
    output_path = Path(__file__).resolve().parent / "eval_results.csv"
    df.to_csv(output_path, index=False)
    print("\nRagas Evaluation Scores:")
    print(df[["user_input", "faithfulness", "answer_relevancy", "context_precision", "context_recall"]])

    assert df["faithfulness"].mean() >= 0.5
    assert df["answer_relevancy"].mean() >= 0.5