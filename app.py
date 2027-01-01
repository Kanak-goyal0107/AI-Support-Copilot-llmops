import os
import streamlit as st
from google import genai
from dotenv import load_dotenv
from rag import create_vector_store, get_context
from pathlib import Path
from langfuse import get_client
# Load environment variables from .env file
load_dotenv()

GEMINI_API = os.getenv("GEMINI_API")
GEMINI_MODEL = os.getenv("GEMINI_MODEL")
langfuse = get_client()
st.set_page_config(
    page_title="Support Copilot",
    page_icon=":robot_face:",
    layout="wide",
    initial_sidebar_state="expanded",
)

if not GEMINI_API or not GEMINI_MODEL:
    st.error("Please set the GEMINI_API and GEMINI_MODEL environment variables in your .env file.")
    st.stop()

st.title("Shopping Support Copilot")
st.caption("This is AI-powered support copilot for shopping. It can help you with product recommendations, order tracking, and more.")

client = genai.Client(api_key=GEMINI_API)

# prompt_path = Path("prompts/support_prompt.txt")
# prompt_template = prompt_path.read_text(encoding="utf-8")

# Load prompt from Langfuse
support_prompt= langfuse.get_prompt(
    "sqb-smart-shopping-assistant",
    label="production"
)
@st.cache_resource
def load_vector_store():
    return create_vector_store()

vector_store = load_vector_store()

question = st.text_area(
    "Ask a question about your product or service:", 
    height=100)

if st.button("Get Answer"):
    if not question.strip():
        st.warning("Please enter a question before generating an answer.")
    else:
        with st.spinner("Generating answer..."):
            try:
                with langfuse.start_as_current_observation(
                    as_type="span",
                    name="support_request",
                    input={"question": question}
                ) as request_span:
                    with langfuse.start_as_current_observation(
                        as_type="retriever",
                        name="policy_retriever",
                        input={"question":question}
                    ) as retrieval_span:
                        context, sources = get_context(vector_store, question)
                        retrieval_span.update(
                            output={
                                "sources": sources,
                                "context": context
                            }
                        )
                    # 1. Retrieve relevant policy documents
                    # 2. Build prompt
                    # prompt = prompt_template.format(context=context, question=question)
                    prompt= support_prompt.compile(
                        context=context,
                        question=question
                    )
                    # 3. Generate answer using Gemini
                    with langfuse.start_as_current_observation(
                        as_type="generation",
                        name="gemini-ans-generation",
                        model=GEMINI_MODEL,
                        input={"question":question}
                    ) as generation:
                        response = client.models.generate_content(
                            model=GEMINI_MODEL,
                            contents=prompt
                        )
                        
                        answer = response.text or ""
                        # Capture token usage when returned by gemini
                        usage_metadata = getattr(
                            response, "usage_metadata", None
                        )
                        usage = {}
                        if usage_metadata:
                            input_tokens= getattr(
                                usage_metadata, "prompt_token_count"
                            )
                            output_tokens = getattr(
                                usage_metadata, "candidates_token_count"
                            )
                            total_tokens = getattr(
                                usage_metadata, "total_token_count", None
                            )
                            if input_tokens is not None:
                                usage["input_tokens"] = input_tokens
                            if output_tokens is not None:
                                usage["output_tokens"] = output_tokens
                            if total_tokens is not None:
                                usage["total_tokens"] = total_tokens
                        generation.update(
                            output={
                                "answer":answer,
                                "retrieved_sources":sources
                            }
                        )

                    st.success("Answer generated successfully!")
                    st.text_area("Answer:", value=answer, height=350)
                    st.write("Sources:")
                    for source in sources:
                        st.write(f"- {source}")
                    if usage:
                        st.caption(
                            f"Tokens - Input: {usage.get('input_tokens', 'N/A')} | "
                            f"Tokens - Output: {usage.get('output_tokens', 'N/A')} | "
                            f"Tokens - Total: {usage.get('total_tokens', 'N/A')} | "
                        )
            except Exception as e:
                st.error(f"An error occurred while generating the answer: {e}")