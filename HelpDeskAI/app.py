import streamlit as st
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 HelpDesk AI")
st.write(
    "HelpDesk AI is a beginner-friendly AI help desk prototype that "
    "reads a support request and predicts whether it belongs to "
    "Technology, Billing, or Account Access."
)


# -----------------------------
# Load Dataset
# -----------------------------
DATA_PATH = Path(__file__).parent / "tickets.csv"


if not DATA_PATH.exists():
    st.error(
        "We couldn't find tickets.csv. Please place the dataset "
        "in the same folder as app.py and try again."
    )
    st.stop()


try:
    df = pd.read_csv(DATA_PATH)
except Exception:
    st.error(
        "We couldn't read tickets.csv. Please check that the file "
        "is a valid CSV and try again."
    )
    st.stop()


# -----------------------------
# Validate Dataset
# -----------------------------
required_columns = ["request", "category"]
expected_categories = {
    "Technology": 30,
    "Billing": 30,
    "Account Access": 30
}

valid_data = True

if not all(column in df.columns for column in required_columns):
    st.error("The CSV must contain both 'request' and 'category' columns.")
    valid_data = False

else:
    # Check missing values
    if df["request"].isna().any() or df["category"].isna().any():
        st.error("The dataset contains missing requests or categories.")
        valid_data = False

    # Check blank values
    if (
        df["request"].astype(str).str.strip().eq("").any()
        or df["category"].astype(str).str.strip().eq("").any()
    ):
        st.error("The dataset contains blank requests or categories.")
        valid_data = False

    # Check total number of requests
    if len(df) != 90:
        st.error(f"The dataset must contain exactly 90 requests. Found {len(df)}.")
        valid_data = False

    # Check category counts
    if df["category"].value_counts().to_dict() != expected_categories:
        st.error(
            "The dataset must contain exactly 30 Technology, "
            "30 Billing, and 30 Account Access requests."
        )
        valid_data = False


if not valid_data:
    st.warning("Please correct the dataset before running the AI model.")
    st.stop()


# -----------------------------
# Train and Evaluate Model
# -----------------------------
@st.cache_data
def train_model(csv_contents):
    # Recreate the dataframe from the CSV contents used as the cache input
    data = pd.read_csv(DATA_PATH)

    X = data["request"]
    y = data["category"]

    # Split into training and testing data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42
    )

    # Create a machine learning pipeline
    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    # Train using training data only
    model.fit(X_train, y_train)

    # Evaluate on testing data
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    return model, accuracy, len(X_test)


# Use the actual CSV contents as a cache input
csv_contents = DATA_PATH.read_bytes()

model, accuracy, test_examples = train_model(csv_contents)


# -----------------------------
# Dataset and Model Statistics
# -----------------------------
st.divider()
st.subheader("📊 Model Information")

st.write("**Dataset Category Counts**")

category_counts = df["category"].value_counts().reindex(
    ["Technology", "Billing", "Account Access"],
    fill_value=0
)

st.bar_chart(category_counts)

col1, col2 = st.columns(2)

with col1:
    st.metric("Test Accuracy", f"{accuracy:.1%}")

with col2:
    st.metric("Test Examples", test_examples)

st.caption(
    "Accuracy measures how often the model correctly categorized fictional "
    "test examples. It does not represent the confidence of an individual prediction."
)


# -----------------------------
# Request Classification
# -----------------------------
st.divider()
st.subheader("💬 Classify a Support Request")

request_text = st.text_area(
    "Enter a support request below:",
    height=180,
    placeholder="Example: I cannot connect to the Wi-Fi on my laptop..."
)

if st.button("Classify Request", type="primary", use_container_width=True):

    if not request_text.strip():
        st.warning("Please enter a support request before classifying.")

    else:
        prediction = model.predict([request_text.strip()])[0]

        st.subheader("Predicted Category")

        st.success(prediction)


# -----------------------------
# Example Requests
# -----------------------------
st.divider()
st.subheader("📝 Example Requests")

examples = [
    "My computer keeps freezing when I open applications.",
    "I was charged twice for my monthly subscription.",
    "I forgot my password and cannot log into my account."
]

for i, example in enumerate(examples, start=1):
    st.markdown(f"**Example {i}:** {example}")


# -----------------------------
# How It Works
# -----------------------------
st.divider()
st.subheader("⚙️ How It Works")

st.markdown("""
1. **Dataset:** The app reads 90 fictional support requests from `tickets.csv`.
2. **Validation:** It checks that the data contains the required columns,
   no missing or blank values, and the correct category counts.
3. **Training:** The data is split into 80% training data and 20% testing data.
4. **TF-IDF:** The text is converted into numerical features based on word importance.
5. **Logistic Regression:** The model learns patterns that help classify requests.
6. **Prediction:** When you enter a request, the trained model predicts its category.
7. **Evaluation:** Test accuracy measures how well the model categorized
   the held-out fictional test examples.
""")

# -----------------------------
# Classroom Disclaimer
# -----------------------------
st.divider()

st.info(
    "Classroom prototype trained on fictional examples. Predictions may be incorrect. "
    "Unrelated requests may still receive a category."
)