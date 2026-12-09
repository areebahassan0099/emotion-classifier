import re
import joblib
import nltk
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)


# ---------- load saved files (cached so they load once) ----------
@st.cache_resource
def load_files():
    model = joblib.load("model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")
    return model, vectorizer


model, vectorizer = load_files()

# ---------- same cleaning as in the notebook ----------
stop_words = set(stopwords.words("english")) - {"not", "no", "nor", "never"}
lemmatizer = WordNetLemmatizer()


def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    words = [lemmatizer.lemmatize(w) for w in words]
    return " ".join(words)


EMOJI = {
    "sadness": "😢",
    "joy": "😄",
    "love": "❤️",
    "anger": "😠",
    "fear": "😨",
    "surprise": "😲",
}

# ---------- interface ----------
st.set_page_config(page_title="Emotion Classifier", page_icon="🧠")
st.title("🧠 Emotion Classifier")
st.write("Type a sentence and the model will predict the emotion it expresses.")

user_text = st.text_area(
    "Your text:",
    height=120,
    placeholder="e.g. I can't believe I finally got the job!",
)

if st.button("Predict"):
    cleaned = clean_text(user_text)
    if not cleaned.strip():
        st.warning("Please enter a sentence with some meaningful words.")
    else:
        probs = model.predict_proba(vectorizer.transform([cleaned]))[0]
        classes = model.classes_
        best = probs.argmax()

        st.subheader(f"Predicted emotion: {EMOJI[classes[best]]} {classes[best].capitalize()}")
        st.write(f"Confidence: **{probs[best]:.1%}**")

        if probs[best] < 0.45:
            st.info("The model is not very confident about this one. "
                    "Try a sentence with a clearer emotion, like 'I feel ...'.")

        st.write("All probabilities:")
        for name, p in sorted(zip(classes, probs), key=lambda x: -x[1]):
            st.write(f"{EMOJI[name]} {name.capitalize()}")
            st.progress(float(p))
            st.caption(f"{p:.1%}")
