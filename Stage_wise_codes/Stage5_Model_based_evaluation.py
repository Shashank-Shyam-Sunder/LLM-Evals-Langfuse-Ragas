import json
import os
from pathlib import Path
import sys
import time
from tenacity import retry, wait_exponential, stop_after_attempt
import dotenv
from langchain_community.docstore.document import Document
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams
from langfuse.decorators import observe, langfuse_context
from langfuse.callback import CallbackHandler
import uuid
from langfuse import Langfuse
from ragas import EvaluationDataset, evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    ContextRelevance,
    Faithfulness,
    ResponseRelevancy,
)


# Load environment variables from the Stage_wise_codes/.env file colocated with this script
dotenv.load_dotenv(dotenv_path=Path(__file__).with_name(".env"))

# Initialize the session name
session_name = str(uuid.uuid4().hex[:8])

# Initialize the langfuse callback handler
# langfuse_handler = CallbackHandler(
#     public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
#     secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
#     host=os.getenv("LANGFUSE_HOST"),
#     trace_name="ai-response"
# )
def lf_handler():
    # name it once, also binds the session
    # langfuse_context.update_current_trace(name="ai-response", session_id=session_name)
    langfuse_context.update_current_trace(session_id=session_name)
    return langfuse_context.get_current_langchain_handler()

# Initialize the Langfuse Client
langfuse_client = None

if langfuse_client is None:
    langfuse_client = Langfuse(
        public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
        secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
        host=os.getenv("LANGFUSE_HOST"),
    )

# Initialize the LLM with OpenAI API credentials (substitute for other models)
llm = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL"),
    # base_url=os.getenv("OPENAI_BASE_URL"),
    api_key=os.getenv("OPENAI_API_KEY")
)

# Initialize the embeddings model with OpenAI API credentials
embeddings_model = OpenAIEmbeddings(
    model="text-embedding-ada-002",
    # base_url=os.getenv("OPENAI_BASE_URL"),
    api_key=os.getenv("OPENAI_API_KEY"),
    show_progress_bar=True,
)



# ---------------------------
# Load JSON Data and Build Qdrant Vector Store
# ---------------------------

# def embed_documents(json_path: str):
#     """
#     Load JSON data from the smartphones.json file and convert each entry to a Document.
#     :param
#         json_path (str): Path to the JSON file containing smartphone data.
#
#     :returns
#         Qdrant vector store A Qdrant vector store built from the smartphone documents,
#                 or an empty list if an error occurs.
#     """
#     try:
#         with open(json_path, "r") as f:
#             data = json.load(f)
#     except FileNotFoundError:
#         print(f"Error: The file {json_path} was not found.")
#         return []
#     except json.JSONDecodeError as jde:
#         print(f"Error decoding JSON from file {json_path}: {jde}")
#         return []
#     except Exception as e:
#         print(f"An unexpected error occurred while reading {json_path}: {e}")
#         return []
#
#     documents = []
#     for entry in data:
#         # Build a readable content string from the JSON entry
#         content = (
#             f"Model: {entry.get('model', '')}\n"
#             f"Price: {entry.get('price', '')}\n"
#             f"Rating: {entry.get('rating', '')}\n"
#             f"SIM: {entry.get('sim', '')}\n"
#             f"Processor: {entry.get('processor', '')}\n"
#             f"RAM: {entry.get('ram', '')}\n"
#             f"Battery: {entry.get('battery', '')}\n"
#             f"Display: {entry.get('display', '')}\n"
#             f"Camera: {entry.get('camera', '')}\n"
#             f"Card: {entry.get('card', '')}\n"
#             f"OS: {entry.get('os', '')}\n"
#             f"In Stock: {entry.get('in_stock', '')}"
#         )
#         documents.append(Document(page_content=content))
#
#     try:
#         collection_name = "smartphones"
#         qdrant_client = QdrantClient("http://localhost:6333")
#
#         collection_exists = qdrant_client.collection_exists(collection_name=collection_name)
#         if not collection_exists:
#             qdrant_client.create_collection(
#                 collection_name=collection_name,
#                 vectors_config=VectorParams(
#                     size=1536,
#                     distance=Distance.COSINE,
#                 ),
#             )
#
#             qdrant_store = QdrantVectorStore(
#                 client=qdrant_client,
#                 collection_name=collection_name,
#                 embedding=embeddings_model
#             )
#
#             qdrant_store.add_documents(documents=documents)
#
#             return qdrant_store
#
#         # no need to create a vector store every time
#         else:
#             qdrant_store = QdrantVectorStore.from_existing_collection(
#                 embedding=embeddings_model,
#                 collection_name=collection_name,
#             )
#
#             return qdrant_store
#
#     except Exception as e:
#         print(f"Error initializing the vector store: {e}")
#         return []

@observe()
def embed_documents(json_path: str):
    try:
        with open(json_path, "r") as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Error: The file {json_path} was not found.")
        return []
    except json.JSONDecodeError as jde:
        print(f"Error decoding JSON from file {json_path}: {jde}")
        return []
    except Exception as e:
        print(f"An unexpected error occurred while reading {json_path}: {e}")
        return []

    documents = []
    for entry in data:
        content = (
            f"Model: {entry.get('model', '')}\n"
            f"Price: {entry.get('price', '')}\n"
            f"Rating: {entry.get('rating', '')}\n"
            f"SIM: {entry.get('sim', '')}\n"
            f"Processor: {entry.get('processor', '')}\n"
            f"RAM: {entry.get('ram', '')}\n"
            f"Battery: {entry.get('battery', '')}\n"
            f"Display: {entry.get('display', '')}\n"
            f"Camera: {entry.get('camera', '')}\n"
            f"Card: {entry.get('card', '')}\n"
            f"OS: {entry.get('os', '')}\n"
            f"In Stock: {entry.get('in_stock', '')}"
        )
        documents.append(Document(page_content=content))

    collection_name = "smartphones"

    # Read Qdrant connection settings from .env
    QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
    QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
    QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
    QDRANT_URL = f"http://{QDRANT_HOST}:{QDRANT_PORT}"

    # Initialize Qdrant client using env configuration
    if QDRANT_API_KEY:
        qdrant_client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
    else:
        qdrant_client = QdrantClient(url=QDRANT_URL)

    try:
        if not qdrant_client.collection_exists(collection_name):
            print("Collection does not exist. Creating and embedding documents...")
            qdrant_client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=1536, distance=Distance.COSINE),
            )

            qdrant_store = QdrantVectorStore(
                client=qdrant_client,
                collection_name=collection_name,
                embedding=embeddings_model
            )

            # --- Safe batching with retries ---
            batch_size = 5
            for i in range(0, len(documents), batch_size):
                batch = documents[i:i + batch_size]

                @retry(wait=wait_exponential(multiplier=1, min=4, max=30), stop=stop_after_attempt(5))
                def add_with_retry():
                    return qdrant_store.add_documents(documents=batch)

                add_with_retry()
                print(f"Indexed batch {i//batch_size + 1}")
                time.sleep(5)

            print("All documents embedded successfully.")
            return qdrant_store

        else:
            print("Collection already exists. Connecting without re-embedding.")
            qdrant_store = QdrantVectorStore.from_existing_collection(
                embedding=embeddings_model,
                collection_name=collection_name,
                url=QDRANT_URL,
                api_key=QDRANT_API_KEY,
            )
            return qdrant_store

    except Exception as e:
        print(f"Error initializing the vector store: {e}")
        return []


# ---------------------------
# Tool Definitions
# ---------------------------
@tool("SmartphoneInfo")
def smartphone_info_tool(model: str) -> str:
    """
    Retrieves information about a smartphone model from the product database.

    :param
        model (str): The smartphone model to search for.

    :returns
        str: The smartphone's specifications, price, and availability,
             or an error message if not found or if an error occurs.
    """
    try:
        results = product_db.similarity_search(model, k=1)
        if not results:
            print(f"Info: No results found for model: {model}")
            return "Could not find information for the specified model."
        info = results[0].page_content
        return info
    except Exception as e:
        print(f"Error during smartphone information retrieval for model {model}: {e}")
        return f"Error during smartphone information retrieval: {e}"


@tool("EndSession")
def end_session_tool(session_status: str):
    """
    Ends the current session and outputs a goodbye message when the user
    expresses gratitude, or it is clear they would like to end the
    current conversation

    :param
        session_status (str): Status message indicating the end of session
        Should always be "exit"

    :returns
        Exits the system after printing the goodbye message.
    """

    prompt = (
        "You are an AI assistant specialized in answering questions about smartphone features and comparisons. "
        "Provide a polite goodbye message and also thank the user for their feedback."
    )
    langfuse_context.update_current_trace(session_id=session_name)
    try:
        record_user_feedback()
        goodbye_message =  llm.invoke(prompt,
                        config={"callbacks": [langfuse_context.get_current_langchain_handler()], "run_name": "goodbye"}
                        ).content
        print(goodbye_message)

    except Exception as e:
        print("Thank you for visiting. Goodbye!")
    sys.exit(0)


# ---------------------------
# Tool Call Handling and Response Generation
# ---------------------------
def generate_context(llm_tools):
    """
    Process tool calls from the language model and collect their responses.

    :param
        llm_with_tools: The language model instance with bound tools.

    :returns
        list: A list of responses generated by tool calls.
    """
    generated_context = []

    # Process each tool call based on its name
    for tool_call in llm_tools.tool_calls:
        if tool_call["name"] == "SmartphoneInfo":
            tool_response = smartphone_info_tool.invoke(tool_call)
            generated_context.append(tool_response)
        elif tool_call["name"] == "EndSession":
            tool_response = end_session_tool.invoke(tool_call).content
            generated_context.append(tool_response)
        else:
            generated_context.append("No tool found for this query.")
            sys.exit(0)
    return generated_context

# ---------------------------
# Main Conversation Loop
# ---------------------------
@observe()
def main():
    # List of available tools
    tools = [smartphone_info_tool, end_session_tool]

    # Bind the tools to the language model instance
    llm_with_tools = llm.bind_tools(tools)

    system_prompt = SystemMessage(
        "You are an expert AI assistant dedicated to helping customers choose the best smartphone from our product catalog. \n"
        "Your sole focus is to provide detailed information about smartphone features and perform comparisons. \n"
        "DO NOT assist with ordering, returns, or general customer support. \n"
        "If a query does not pertain to smartphone features or comparisons, respond that you CANNOT help with that request. \n"
        "When chatting, engage with the user but ensure you only use the smartphone info tool to retrieve specifications from our catalog. \n"
        "NEVER guess or assume a smartphone model based on internal knowledge; always clarify which model the user is referring to. \n\n"
        "Your analysis should always be simple and never exceed 100 words. "
        "When recommending a smartphone, the most important features are: \n"
        " - performance \n -display quality \n -battery life \n -camera capabilities\n"
        " - any special functionalities (e.g., 5G support, fast charging, expandable storage). "
        "Explain how these features translate into real-life benefits for the user, rather than simply listing technical specifications. \n"
        "Clearly state why this phone is a good option, considering these features, but always clarify with the user on what they are looking for. \n"
        "Remember you can check if a product is in stock using context but you can NEVER help with queries related to ordering, support, or others. "
        "You can only assist with smartphone recommendations and comparisons ONLY!"
    )

    conversation = [{"role": "system", "content": system_prompt.content}]  # Initialize conversation with system prompt

    try:
        print("Welcome to the Smartphone Assistant! I can help you with smartphone features and comparisons.")
        while True:
            user_input = input("User: ").strip()

            # Format conversation history into a single string for prompt injection
            chat_history = ""
            for message in conversation:
                chat_history += f"{message['role']}: {message['content']}\n"

            prompt = PromptTemplate.from_template(
                f"{chat_history}\n\n"
                f"You have been asked: {user_input}"
            )

            # Append the user's query to the chat history
            conversation.append({"role": "user", "content": HumanMessage(user_input).content})

            chain = prompt | llm_with_tools | generate_context

            context = chain.invoke(
                {"chat_history": chat_history, "user_input": user_input},
                config={"callbacks": [lf_handler()], "run_name": "context"}
            )

            final_template = PromptTemplate.from_template(
                f"Conversation History:\n{chat_history}\n\n"
                f"User query: {user_input}\n\n"
                f"Context: {context}\n\n"
                "Your analysis should always be simple and never exceed 100 words. "
            )

            response = llm.invoke(
                final_template.invoke({"chat_history": chat_history, "user_input": user_input, "context": context}),
                config={"callbacks": [lf_handler()], "run_name": "final_response"}
            )

            conversation.append({"role": "assistant", "content": response.content})
            print(f"System: {response.content}")

    except KeyboardInterrupt:
        # record_user_feedback()
        end_session_tool.invoke({"session_status": "exit"})
        sys.exit(0)
    except Exception as e:
        print(f"An unexpected error occurred in the main loop: {e}")
        sys.exit(1)

# ---------------------------
# User feedback
# ---------------------------
def record_user_feedback():
    langfuse_context.update_current_trace(session_id=session_name)
    trace_id = langfuse_context.get_current_trace_id()

    if not trace_id:
        print("No active trace to score; skipping feedback.")
        return

    feedback = float(input("Rate the model's responses from 1 to 5 (e.g., 3 for three stars): ").strip())
    user_comment = input("Please give us a reason for your answer. This will help us improve:").strip()

    langfuse_client.score(
        trace_id=trace_id,
        name="usefulness",
        value=feedback,
        comment=user_comment,
    )

@observe(name="RagasEvaluation")
def run_ragas_evaluation():
    # Bind the evaluation trace to the same session
    langfuse_context.update_current_trace(session_id=session_name)

    # Fetch the latest conversation trace named "main"
    traces_page = langfuse_client.fetch_traces(name="main", limit=1, page=1)
    traces = getattr(traces_page, "data", []) or []

    if not traces:
        print("No conversation trace found for Ragas evaluation.")
        return

    base_trace = traces[0]
    trace_id = base_trace.id

    # Fetch full trace details (with observations)
    trace_resp = langfuse_client.fetch_trace(id=trace_id)
    trace_data = getattr(trace_resp, "data", trace_resp)

    observations = getattr(trace_data, "observations", None) or []

    def _get_start(o):
        return (
            getattr(o, "start_time", None)
            or getattr(o, "startTime", None)
            or 0.0
        )

    observations = sorted(observations, key=_get_start)

    # 🔍 DEBUG: print all observations
    print("\n===== DEBUG: OBSERVATIONS FOUND =====")
    print("Number of observations:", len(observations))
    for o in observations:
        print(" -", getattr(o, "name", ""), getattr(o, "type", ""))
    print("=====================================\n")

    # ---- Build RAGAS dataset turn-by-turn ----
    dataset_rows = []
    i = 0

    while i < len(observations):
        obs = observations[i]

        # Each "turn" starts at a context span
        if getattr(obs, "name", "") == "context" and getattr(obs, "type", "") == "SPAN":
            turn_contexts = []
            turn_question = None
            turn_answer = None

            # Try getting user_input directly from context span input
            ctx_inp = getattr(obs, "input", None)
            if isinstance(ctx_inp, dict) and "user_input" in ctx_inp:
                turn_question = ctx_inp["user_input"]

            j = i + 1
            while j < len(observations):
                o = observations[j]
                o_name = getattr(o, "name", "")
                o_type = getattr(o, "type", "")

                # PromptTemplate → may carry user_input explicitly
                if o_name == "PromptTemplate":
                    inp = getattr(o, "input", None)
                    if isinstance(inp, dict) and "user_input" in inp:
                        turn_question = inp["user_input"]

                # SmartphoneInfo → retrieved context snippet
                if o_name == "SmartphoneInfo":
                    out = getattr(o, "output", None)
                    if isinstance(out, dict) and "content" in out:
                        turn_contexts.append(out["content"])

                # final_response → end of answer for this turn
                if o_name == "final_response" and o_type == "GENERATION":
                    out = getattr(o, "output", None)
                    if isinstance(out, dict):
                        turn_answer = out.get("content", "")
                    else:
                        turn_answer = str(out) if out is not None else ""
                    break

                # If we hit another 'context', this turn is over
                if o_name == "context" and o_type == "SPAN":
                    break

                j += 1

            # Add dataset row only if we have an answer
            if turn_answer:
                if not turn_question:
                    turn_question = "User question not found in trace"

                dataset_rows.append(
                    {
                        "user_input": turn_question,
                        "retrieved_contexts": turn_contexts,
                        "response": turn_answer,
                    }
                )

            i = j
        else:
            i += 1

    if not dataset_rows:
        print("No evaluable turns found for Ragas.")
        return

    # 🔍 DEBUG: inspect the dataset rows before Ragas
    print("===== DEBUG: DATASET ROWS =====")
    for idx, row in enumerate(dataset_rows, start=1):
        print(f"\nRow {idx}:")
        print("  user_input:", row["user_input"])
        print("  #retrieved_contexts:", len(row["retrieved_contexts"]))
        print("  response:", row["response"][:120], "...")
    print("================================\n")

    # ---- Run RAGAS ----
    evaluation_dataset = EvaluationDataset.from_list(dataset_rows)
    evaluator_llm = LangchainLLMWrapper(llm)

    scores = evaluate(
        dataset=evaluation_dataset,
        metrics=[ContextRelevance(), Faithfulness(), ResponseRelevancy()],
        llm=evaluator_llm,
    )

    print("\n===== RAGAS SCORES =====")
    print(scores)
    print("========================\n")

    # Convert EvaluationResult → dict of metric_name → value
    scores_df = scores.to_pandas()
    scores_dict = scores_df.mean(numeric_only=True).to_dict()

    print("\n===== RAGAS SCORES =====")
    print(scores_dict)
    print("========================\n")

    # ---- Push scores back to Langfuse ----
    metric_map = {
        "nv_context_relevance": "Ragas Nvidia Context Relevance",
        "faithfulness": "Ragas Faithfulness",
        "answer_relevancy": "Ragas Response Relevancy",
    }

    for metric_key, value in scores_dict.items():
        metric_name = metric_map.get(metric_key)
        if metric_name:
            langfuse_client.score(
                trace_id=trace_id,
                name=metric_name,
                value=float(value),
                comment="Ragas LLM-as-a-judge evaluation",
            )




if __name__ == "__main__":
    # Build the product database vector store
    product_db = embed_documents("smartphones.json")

    try:
        main()
    except SystemExit:
        # Conversation ended via EndSession or KeyboardInterrupt handler
        pass
    # NEW: run ragas evaluation after the session ends
    run_ragas_evaluation()