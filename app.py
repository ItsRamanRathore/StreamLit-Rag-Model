import streamlit as st
import chromadb
from sentence_transformers import SentenceTransformer
from PIL import Image
import requests
from io import BytesIO
import os
import json
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent
from langchain_core.tools import tool
# pyrefly: ignore [missing-import]
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

load_dotenv()

# Page config
st.set_page_config(page_title="TailorTalk AI", page_icon="👗", layout="wide")

st.title("👗 TailorTalk AI - Visual Similarity Assistant")

# Initialize models
@st.cache_resource
def load_clip_model():
    return SentenceTransformer('clip-ViT-L-14')

@st.cache_resource
def get_chroma_collection():
    chroma_client = chromadb.PersistentClient(path="./chroma_db")
    return chroma_client.get_collection(name="clothing_images_v2")

model = load_clip_model()

try:
    collection = get_chroma_collection()
except Exception as e:
    st.error("Could not load ChromaDB collection. Have you run `build_index.py` yet?")
    st.stop()

try:
    gemini_api_key = st.secrets["GEMINI_API_KEY"]
except Exception:
    gemini_api_key = os.getenv("GEMINI_API_KEY")

if not gemini_api_key:
    st.warning("Please set your GEMINI_API_KEY in the Streamlit secrets or local .env file.")
    st.stop()

# Helper function to display results
def display_results(results):
    st.write("### Found these similar items:")
    cols = st.columns(3)
    for idx, (id, metadata, distance) in enumerate(zip(results['ids'][0], results['metadatas'][0], results['distances'][0])):
        with cols[idx % 3]:
            st.image(metadata['image_url'], use_container_width=True)
            st.write(f"**{metadata['name']}**")
            st.write(f"Price: ₹{metadata['discounted_price']} (Retail: ₹{metadata['retail_price']})")
            st.markdown(f"[View on Website]({metadata['website_link']})")

import base64
def get_image_description(image: Image.Image, llm_model) -> str:
    buffered = BytesIO()
    image.save(buffered, format="JPEG")
    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
    
    prompt = "Describe this saree. Focus on main color, border color, fabric type (e.g. Banarasi, Organza), and patterns. Be concise, just list the keywords."
    message = HumanMessage(
        content=[
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_str}"}}
        ]
    )
    response = llm_model.invoke([message])
    content = response.content
    if isinstance(content, list):
        text_parts = [part['text'] for part in content if isinstance(part, dict) and 'text' in part]
        return " ".join(text_parts)
    return str(content)

# Define the Tool
@tool
def find_similar_clothing(query: str = "") -> str:
    """
    Finds visually similar clothing from the catalogue based on the user's uploaded image.
    Call this tool when the user asks to find similar items, wants to search using their uploaded image, or submits a new image for search.
    """
    if "search_image" not in st.session_state or st.session_state.search_image is None:
        return "Error: No image has been uploaded yet. Ask the user to upload an image using the sidebar first."
    
    image = st.session_state.search_image
    try:
        # Hybrid Search
        description = get_image_description(image, llm)
        image_embedding = model.encode(image)
        text_embedding = model.encode(description)
        hybrid_embedding = ((image_embedding + text_embedding) / 2.0).tolist()
        
        results = collection.query(
            query_embeddings=[hybrid_embedding],
            n_results=6
        )
        if not results or not results['ids'] or len(results['ids'][0]) == 0:
            return "No similar items found in the database."
        
        # Save results to session state so UI can display them
        st.session_state.latest_search_results = results
        
        # Format a JSON summary to return to the LLM
        summary = []
        for metadata in results['metadatas'][0]:
            summary.append({
                "name": metadata.get('name', 'Unknown'),
                "price": metadata.get('discounted_price', 'Unknown')
            })
            
        return f"Successfully found 6 similar items in the vector database. Summary of items found: {json.dumps(summary)}. Tell the user you found some visually similar items and that they are displayed on the screen below."
    except Exception as e:
        return f"Error during image search: {str(e)}"

tools = [find_similar_clothing]

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash", google_api_key=gemini_api_key)

# Setup Agent
agent_executor = create_react_agent(llm, tools, prompt="You are a helpful AI fashion assistant for TailorTalk. You help users find clothing and answer fashion queries. You have access to a tool to find visually similar clothing based on user-uploaded images.")

# Initialize chat history and state
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! I am your TailorTalk fashion assistant. You can ask me questions about our catalogue, or upload an image to find visually similar clothing."}
    ]
if "search_image" not in st.session_state:
    st.session_state.search_image = None
if "latest_search_results" not in st.session_state:
    st.session_state.latest_search_results = None
if "needs_search" not in st.session_state:
    st.session_state.needs_search = False

# Sidebar for image upload
with st.sidebar:
    st.header("Search by Image")
    uploaded_file = st.file_uploader("Upload an image of clothing to find similar items", type=['jpg', 'jpeg', 'png', 'webp'])
    image_url_input = st.text_input("Or enter an image URL")

    if uploaded_file is not None:
        if st.session_state.get("last_uploaded_name") != uploaded_file.name:
            st.session_state.last_uploaded_name = uploaded_file.name
            st.session_state.needs_search = True
            
        search_image = Image.open(uploaded_file).convert("RGB")
        st.session_state.search_image = search_image
        st.image(search_image, caption="Uploaded Image", use_container_width=True)
    elif image_url_input:
        if st.session_state.get("last_url_input") != image_url_input:
            st.session_state.last_url_input = image_url_input
            st.session_state.needs_search = True
            
        import re
        try:
            headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
            response = requests.get(image_url_input, timeout=10, headers=headers)
            content_type = response.headers.get('Content-Type', '')
            
            if 'text/html' in content_type:
                # Try to extract og:image
                match = re.search(r'<meta[^>]*property=[\'"]og:image[\'"][^>]*content=[\'"]([^\'"]+)[\'"]', response.text, re.IGNORECASE)
                if not match:
                    match = re.search(r'<meta[^>]*content=[\'"]([^\'"]+)[\'"][^>]*property=[\'"]og:image[\'"]', response.text, re.IGNORECASE)
                
                if match:
                    img_url = match.group(1)
                    response = requests.get(img_url, timeout=10, headers=headers)
                else:
                    st.error("Could not find an image on that webpage. Please provide a direct image URL.")
                    st.stop()
                    
            search_image = Image.open(BytesIO(response.content)).convert("RGB")
            st.session_state.search_image = search_image
            st.image(search_image, caption="Image from URL", use_container_width=True)
        except Exception as e:
            st.error(f"Error loading image from URL: {e}")

    if st.session_state.needs_search and st.session_state.search_image is not None:
        st.session_state.needs_search = False
        st.session_state.messages.append({"role": "user", "content": "Please find items similar to the image I provided."})
        with st.spinner("Analyzing image and searching database..."):
            try:
                description = get_image_description(st.session_state.search_image, llm)
                st.session_state.messages.append({"role": "assistant", "content": f"*(I see: {description})*"})
                
                image_embedding = model.encode(st.session_state.search_image)
                text_embedding = model.encode(description)
                hybrid_embedding = ((image_embedding + text_embedding) / 2.0).tolist()
                
                results = collection.query(query_embeddings=[hybrid_embedding], n_results=6)
                
                if results and results['ids'] and len(results['ids'][0]) > 0:
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": "Here are the most visually similar items I found in our catalogue:",
                        "results_to_display": results
                    })
                else:
                    st.session_state.messages.append({"role": "assistant", "content": "I couldn't find any similar items in the database."})
            except Exception as e:
                st.session_state.messages.append({"role": "assistant", "content": f"Error during search: {e}"})
        st.rerun()

# Display chat messages
for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        
        # Display search results if this message triggered a successful search
        if msg.get("results_to_display"):
            display_results(msg["results_to_display"])

# Chat input
if user_input := st.chat_input("Ask me about fashion..."):
    # Clear previous search results so they don't unexpectedly persist for new queries
    st.session_state.latest_search_results = None

    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            # Convert messages to format expected by agent
            chat_history = []
            for msg in st.session_state.messages[:-1]: # exclude the latest user message
                if msg["role"] == "user":
                    chat_history.append(HumanMessage(content=msg["content"]))
                elif msg["role"] == "assistant":
                    chat_history.append(AIMessage(content=msg["content"]))
            
            try:
                # Invoke Agent
                response = agent_executor.invoke({
                    "messages": chat_history + [HumanMessage(content=user_input)]
                })
                
                output_content = response["messages"][-1].content
                st.markdown(output_content)
                
                # Check if the tool updated the search results
                results = st.session_state.latest_search_results
                
                if results:
                    display_results(results)
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": output_content,
                        "results_to_display": results
                    })
                else:
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": output_content
                    })

            except Exception as e:
                error_msg = f"Sorry, I encountered an error: {str(e)}"
                st.markdown(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
