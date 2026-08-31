import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re

# ---------------- PAGE SETTINGS ----------------

st.set_page_config(
    page_title="FAQ Chatbot",
    page_icon="💬",
    layout="centered"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.main-title {
    font-size: 45px;
    font-weight: 700;
    text-align: center;
}

.subtitle {
    text-align: center;
    color: #aaaaaa;
    font-size: 18px;
    margin-bottom: 30px;
}

.answer-box {
    padding: 15px;
    border-radius: 10px;
    margin-top: 10px;
}

.footer {
    text-align: center;
    color: #888888;
    margin-top: 30px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- TITLE ----------------

st.markdown(
    '<div class="main-title">💬 FAQ Chatbot</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Ask questions and get intelligent answers instantly.</div>',
    unsafe_allow_html=True
)

# ---------------- FAQ DATA ----------------

faqs = {
    "What is artificial intelligence?":
        "Artificial Intelligence (AI) is the simulation of human intelligence in machines that can learn, reason, and make decisions.",

    "What is machine learning?":
        "Machine Learning is a branch of Artificial Intelligence that allows computers to learn from data and improve their performance without being explicitly programmed.",

    "What is deep learning?":
        "Deep Learning is a subset of Machine Learning that uses multi-layered neural networks to learn complex patterns from large amounts of data.",

    "What is natural language processing?":
        "Natural Language Processing (NLP) is a field of AI that enables computers to understand, interpret, and process human language.",

    "What is computer vision?":
        "Computer Vision is a field of AI that enables computers to understand and analyze images and videos.",

    "What is a neural network?":
        "A neural network is a machine learning model inspired by the human brain. It consists of interconnected nodes called neurons.",

    "What is supervised learning?":
        "Supervised learning is a machine learning technique where a model learns from labeled training data.",

    "What is unsupervised learning?":
        "Unsupervised learning is a machine learning technique where the model discovers patterns in data without labeled answers.",

    "What is reinforcement learning?":
        "Reinforcement learning is a machine learning method where an agent learns by interacting with an environment and receiving rewards or penalties.",

    "What is a chatbot?":
        "A chatbot is a software application that communicates with users through text or voice using predefined rules or artificial intelligence.",

    "What is data science?":
        "Data Science is the field of extracting useful insights and knowledge from structured and unstructured data.",

    "What is Python?":
        "Python is a popular high-level programming language widely used in web development, data science, artificial intelligence, and machine learning."
}

questions = list(faqs.keys())
answers = list(faqs.values())

# ---------------- TEXT NORMALIZATION ----------------

def normalize_text(text):
    text = text.lower().strip()

    replacements = {
        "ai": " artificial intelligence ",
        "a.i": " artificial intelligence ",
        "ml": " machine learning ",
        "m.l": " machine learning ",
        "dl": " deep learning ",
        "n l p": " natural language processing ",
        "nlp": " natural language processing ",
        "cv": " computer vision ",
        "what does": "what is",
        "tell me about": "what is",
        "can you explain": "what is",
        "explain": "what is"
    }

    for old, new in replacements.items():
        text = re.sub(r"\b" + re.escape(old) + r"\b", new, text)

    return text


# Normalize FAQ questions
normalized_questions = [
    normalize_text(question)
    for question in questions
]

# ---------------- NLP MODEL ----------------

vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2)
)

faq_vectors = vectorizer.fit_transform(normalized_questions)

# ---------------- SESSION STATE ----------------

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ---------------- EXAMPLE QUESTIONS ----------------

st.subheader("💡 Example Questions")

examples = [
    "What is AI?",
    "Explain machine learning",
    "What is deep learning?",
    "What is NLP?",
    "What is computer vision?",
    "What is a neural network?"
]

selected_example = st.selectbox(
    "Choose an example:",
    ["Select an example..."] + examples
)

# ---------------- USER INPUT ----------------

user_question = st.text_input(
    "🔎 Ask your question",
    placeholder="Example: What is artificial intelligence?"
)

# ---------------- BUTTONS ----------------

col1, col2 = st.columns(2)

with col1:
    ask_button = st.button(
        "🤖 Ask Chatbot",
        use_container_width=True
    )

with col2:
    clear_button = st.button(
        "🗑️ Clear Chat",
        use_container_width=True
    )

# ---------------- CLEAR CHAT ----------------

if clear_button:
    st.session_state.chat_history = []
    st.rerun()

# ---------------- CHATBOT ----------------

if ask_button:

    if selected_example != "Select an example..." and not user_question:
        user_question = selected_example

    if not user_question.strip():

        st.warning("⚠️ Please enter a question first.")

    else:

        # Normalize user's question
        normalized_user_question = normalize_text(user_question)

        # Convert question into TF-IDF vector
        user_vector = vectorizer.transform(
            [normalized_user_question]
        )

        # Calculate similarity
        similarity_scores = cosine_similarity(
            user_vector,
            faq_vectors
        )

        best_match_index = similarity_scores.argmax()

        confidence = similarity_scores[0][best_match_index]

        # ---------------- ANSWER ----------------

        if confidence >= 0.10:

            response = answers[best_match_index]

            matched_question = questions[best_match_index]

        else:

            response = (
                "Sorry, I couldn't find a suitable answer "
                "for your question. Please try asking it differently."
            )

            matched_question = "No matching FAQ found."

        # Save conversation
        st.session_state.chat_history.append({
            "question": user_question,
            "answer": response,
            "confidence": confidence,
            "matched_question": matched_question
        })

# ---------------- CONVERSATION ----------------

if st.session_state.chat_history:

    st.divider()

    st.subheader("💬 Conversation")

    for item in reversed(st.session_state.chat_history):

        with st.chat_message("user"):
            st.write(item["question"])

        with st.chat_message("assistant"):
            st.write(item["answer"])

            if item["confidence"] >= 0.10:
                st.caption(
                    f"🎯 Match confidence: "
                    f"{item['confidence'] * 100:.1f}%"
                )

# ---------------- FAQ TOPICS ----------------

st.divider()

st.subheader("📚 Available FAQ Topics")

topics = [
    "Artificial Intelligence",
    "Machine Learning",
    "Deep Learning",
    "Natural Language Processing",
    "Computer Vision",
    "Neural Networks",
    "Supervised Learning",
    "Unsupervised Learning",
    "Reinforcement Learning",
    "Chatbots",
    "Data Science",
    "Python"
]

for topic in topics:
    st.write(f"• {topic}")

# ---------------- FOOTER ----------------

st.divider()

st.markdown(
    '<div class="footer">💬 FAQ Chatbot | CodeAlpha AI Internship Project</div>',
    unsafe_allow_html=True
)