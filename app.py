# TASK 13: Deploy the Sentiment Analysis Application Using Streamlit
import streamlit as st
import joblib
import re
from nltk.stem import PorterStemmer
# Page configuration
st.set_page_config(
    page_title = "Restaurant Review Sentiment Analysis",
    page_icon = "🍽️",
    layout = "centered"
)
# Load saved model and vectorizer
@st.cache_resource
def load_artifacts():
    artifacts = joblib.load(
        "saved_model/sentiment_model.pkl"
    )
    return artifacts
artifacts = load_artifacts()
model = artifacts["model"]
vectorizer = artifacts["vectorizer"]
stop_words = set(artifacts["stop_words"])
stemmer = PorterStemmer()
# Test preprocessing function
def preprocess_review(review):
    review = review.lower()
    review = re.sub(r'[\w\s]', '', review)
    review = re.sub(r'[^a-zA-Z\s]', '', review)
    review = re.sub(r'\s+', ' ', review).strip()
    review = ' '.join(
        word for word in review.split()
        if word not in stop_words
    )
    review = ' '.join(
        stemmer.stem(word) for word in review.split()
    )
    return review
# Application title
st.title("🍽️ Restaurant Review Sentiment Analysis")
st.write(
    "Enter a restaurant review below to predict"
    "whether the sentiment is positive or negative."
)
# Review input
review = st.text_area(
    "Enter your restaurant review:",
    height = 150,
    placeholder = "Type your review here...",
    key = "review_input"
)
# Clear input funtion
def clear_review():
    st.session_state["review-input"] = ""
# Buttons
col1, col2 = st.columns(2)
with col1:
    predict_button = st.button(
        "Predict Sentiment",
        use_container_width = True
    )
with col2:
    st.button(
        "Clear Input",
        on_click = clear_review,
        use_container_width = True
    )
# Prediction
if predict_button:
    if review.strp() == "":
        st.warning("Please enter a restaurant review.")
    else:
        cleaned_review = preprocess_review(review)
        review_vector = vectorizer.transform(
            [cleaned_review]
        )
        prediction = model.predict(review_vector)[0]
        probabilities = model.predict_proba(review_vector)[0]
        classes = list(model.classes_)
        negative_probability = probabilities[
            classes.index(0)
        ] * 100
        positive_probability = probabilities[
            classes.index(1)
        ] * 100
        if prediction == 1:
            st.success("Prediction Sentiment: Positive 😊")
        else:
            st.error("Predicted Sentiment: Negative 😒")
        st.subheader("Prediction Probability")
        st.write(
            f"Positive: {Positive_Probability:.2f}%"
        )
        st.progress(
            float(positive_probability / 100)
        )
        st.write(
            f"Negative: {negative_probability:.2f}%"
        )
        st.progress(
            float(negative_probability / 100)
        )
