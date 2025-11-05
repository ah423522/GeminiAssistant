import os
from dotenv import load_dotenv
import streamlit as st
from PIL import Image
from io import BytesIO
from google import genai
from google.genai import types

# --------------------------------------------
# Setup
# --------------------------------------------
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    st.error("GEMINI_API_KEY not found in .env!")
    st.stop()

client = genai.Client(api_key=api_key)

st.set_page_config(page_title="Gemini Personal Assistant")
st.title("🤖 Gemini Personal Assistant")

# --------------------------------------------
# Helper Functions
# --------------------------------------------

def summarize_text(text):
    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=f"Summarize this text clearly:\n{text}"
    )
    return response.text

def explain_concept(topic):
    """Explain a concept clearly for studying."""
    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=f"Explain the following concept clearly and concisely for study purposes:\n{topic}"
    )
    return response.text

def create_flashcards(topic):
    """Generate 3 simple Q&A flashcards for a topic."""
    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=f"Create 3 simple Q&A flashcards for studying the topic: {topic}"
    )
    return response.text

def make_todo_list(items):
    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=f"Make a short daily to-do list using these tasks: {items}"
    )
    return response.text

def calculate(a, b, operation):
    if operation == "Add":
        return a + b
    elif operation == "Subtract":
        return a - b
    elif operation == "Multiply":
        return a * b
    else:
        return "Choose an operation."

from google.genai import types

from google.genai import types

def analyze_image(uploaded_image):
    """Ask Gemini what it sees in an uploaded picture."""
    image_bytes = uploaded_image.read()

    # These factory methods work in the current stable SDK
    image_part = types.Part.from_bytes(image_bytes, mime_type=uploaded_image.type)
    text_part = types.Part.from_text("Describe what is in this picture.")

    response = client.models.generate_content(
        model="gemini-2.0-pro-vision",
        contents=[image_part, text_part],
    )

    return response.text


# --------------------------------------------
# App Interface
# --------------------------------------------
menu = st.sidebar.selectbox(
    "Pick a tool:",
    [
        "Summarize Text",
        "Explain Concept",
        "Study Flashcards",
        "Make To-Do List",
        "Calculator",
        "Analyze Image",
        "Generate Image"
    ]
)

# ---------------- Summarize Text ----------------
if menu == "Summarize Text":
    st.subheader("📝 Summarize Text")
    text = st.text_area("Enter text here:")
    if st.button("Summarize"):
        st.write(summarize_text(text))

# ---------------- Explain Concept ----------------
elif menu == "Explain Concept":
    st.subheader("📚 Explain Concept")
    topic = st.text_input("Enter a concept or topic to study:")
    if st.button("Explain"):
        st.write(explain_concept(topic))

# ---------------- Study Flashcards ----------------
elif menu == "Study Flashcards":
    st.subheader("📝 Study Flashcards")
    topic = st.text_input("Enter a topic to create flashcards for:")
    if st.button("Generate Flashcards"):
        st.write(create_flashcards(topic))

# ---------------- Make To-Do List ----------------
elif menu == "Make To-Do List":
    st.subheader("📋 Make a To-Do List")
    items = st.text_input("Enter tasks separated by commas:")
    if st.button("Create"):
        st.write(make_todo_list(items))

# ---------------- Calculator ----------------
elif menu == "Calculator":
    st.subheader("🧮 Simple Calculator")
    a = st.number_input("First number:", 0)
    b = st.number_input("Second number:", 0)
    operation = st.selectbox("Operation:", ["Add", "Subtract", "Multiply"])
    if st.button("Calculate"):
        st.success(f"Result: {calculate(a, b, operation)}")

# ---------------- Analyze Image ----------------
elif menu == "Analyze Image":
    st.subheader("🖼️ Analyze Image")
    file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if file and st.button("Analyze"):
        st.image(file, caption="Uploaded Image", width=300)
        st.write(analyze_image(file))

# ---------------- Generate Image ----------------
elif menu == "Generate Image":
    st.subheader("🎨 Generate an Image")
    description = st.text_area("Describe the image you want:")

    if st.button("Generate Image"):
        if description.strip():
            with st.spinner("Generating image... ⏳"):
                try:
                    # Use a model capable of image generation
                    response = client.models.generate_content(
                        model="gemini-2.5-flash-image",  # make sure this model is enabled for your API
                        contents=description,
                        config=types.GenerateContentConfig(
                            response_modalities=["Image"]
                        )
                    )
                    # Attempt to extract the image bytes
                    # One version of the SDK:
                    if hasattr(response, "images") and len(response.images) > 0:
                        image_bytes = response.images[0]
                        image = Image.open(BytesIO(image_bytes))
                    else:
                        # Fallback: loop through parts
                        image = None
                        for candidate in response.candidates:
                            for part in candidate.content.parts:
                                if part.inline_data is not None:
                                    image = Image.open(BytesIO(part.inline_data.data))
                                    break
                            if image:
                                break
                        if image is None:
                            raise Exception("No image returned in response")
                    st.image(image, caption="Generated by Gemini", use_container_width=True)
                except Exception as e:
                    st.error(f"Error generating image: {e}")
        else:
            st.warning("Please describe the image first.")