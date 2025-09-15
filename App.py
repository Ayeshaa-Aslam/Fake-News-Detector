import streamlit as st
import joblib
import re
import spacy
from nltk.corpus import stopwords

# Load NLP model 
nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
stop_words = set(stopwords.words("english"))

# Load trained model & vectorizer
model = joblib.load("NBModel/fake_news_nb_model.pkl")
vectorizer = joblib.load("NBModel/tfidf_vectorizer.pkl")

# Text cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)  # remove URLs
    # keep punctuation this time if you want!
    doc = nlp(text)
    tokens = [token.lemma_ for token in doc 
              if token.text not in stop_words and not token.is_punct]
    return " ".join(tokens)

def custom_css():
    st.markdown("""
        <style>
        .stApp {
            background-color: #0a192f;
        }
        </style>
    """, unsafe_allow_html=True)

custom_css()

# UI
st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

st.title("📰 Fake News Detection App")
st.markdown("### Check if a news article is 'Fake or True' in seconds")

user_input = st.text_area("Paste your news article below:", height=180, placeholder="Type or paste a news article here...")

if st.button("Analyze News"):
    if user_input.strip() == "":
        st.warning("Please enter some text to analyze!")
    else:
        cleaned = clean_text(user_input)
        vectorized = vectorizer.transform([cleaned])
        prediction = model.predict(vectorized)[0]
        prob = model.predict_proba(vectorized)[0]

        if prediction == 1:
            st.error(f"This looks like **Fake News** (Confidence: {prob[1]*100:.2f}%)")
        else:
            st.success(f"This looks like **True / Real News** (Confidence: {prob[0]*100:.2f}%)")
