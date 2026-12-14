import os
import re
import io
import joblib
import pandas as pd

from flask import Flask, render_template, request, jsonify, send_file

app = Flask(__name__)

# ==========================================
# 1. LOAD MODEL AND ENCODER
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(os.path.dirname(BASE_DIR), "Models")

model = joblib.load(os.path.join(MODEL_DIR, "best_model.pkl"))
feature_columns = joblib.load(os.path.join(MODEL_DIR, "feature_columns.pkl"))
category_encoder = joblib.load(os.path.join(MODEL_DIR, "category_encoder.pkl"))

print("Model loaded successfully!")
print("Available categories:", list(category_encoder.classes_))


# ==========================================
# 2. CATEGORY ENCODING
# ==========================================

def encode_category(category):

    category = str(category).strip()

    # Convert user-friendly category names
    # into the exact training category format

    category_mapping = {
        'books': 'Books_5',
        'electronics': 'Electronics_5',
        'home and kitchen': 'Home_and_Kitchen_5',
        'home_and_kitchen': 'Home_and_Kitchen_5',
        'kindle store': 'Kindle_Store_5',
        'kindle_store': 'Kindle_Store_5',
        'pet supplies': 'Pet_Supplies_5',
        'pet_supplies': 'Pet_Supplies_5',
        'sports and outdoors': 'Sports_and_Outdoors_5',
        'sports_and_outdoors': 'Sports_and_Outdoors_5',
        'tools and home improvement': 'Tools_and_Home_Improvement_5',
        'tools_and_home_improvement': 'Tools_and_Home_Improvement_5'
    }

    normalized_category = category.lower()

    actual_category = category_mapping.get(normalized_category)

    if actual_category is None:
        raise ValueError(
            f"Invalid category: {category}"
        )

    if actual_category not in category_encoder.classes_:
        raise ValueError(
            f"Category not found in trained encoder: {actual_category}"
        )

    return int(
        category_encoder.transform([actual_category])[0]
    )

# ==========================================
# 3. FEATURE EXTRACTION
# ==========================================

def extract_features(text, rating, category):

    text = str(text)
    cleaned_text = text.lower()

    # Clean text
    cleaned_text = re.sub(
        r'[^a-zA-Z0-9\s]', '', cleaned_text
    )

    cleaned_text = re.sub(
        r'\s+', ' ', cleaned_text
    ).strip()

    # Basic features
    text_length = len(cleaned_text)
    word_count = len(cleaned_text.split())

    # Punctuation features
    exclamation_count = text.count('!')
    question_count = text.count('?')
    period_count = text.count('.')

    # Uppercase ratio
    alphabetic_chars = [
        c for c in text if c.isalpha()
    ]

    if alphabetic_chars:

        uppercase_ratio = (
            sum(c.isupper() for c in alphabetic_chars)
            / len(alphabetic_chars)
        )

    else:
        uppercase_ratio = 0

    # Additional features
    has_quotes = int(
        "'" in text or '"' in text
    )

    ellipsis_count = len(
        re.findall(r'\.{3,}', text)
    )

    repeated_chars = len(
        re.findall(r'(.)\1{2,}', text.lower())
    )

    has_digits = int(
        bool(re.search(r'\d', text))
    )

    # Encode category
    category_encoded = encode_category(category)

    # Create feature dictionary
    features = {

        'text_length': text_length,
        'word_count': word_count,
        'exclamation_count': exclamation_count,
        'question_count': question_count,
        'period_count': period_count,
        'uppercase_ratio': uppercase_ratio,
        'has_quotes': has_quotes,
        'ellipsis_count': ellipsis_count,
        'repeated_chars': repeated_chars,
        'has_digits': has_digits,
        'rating': float(rating),
        'category_encoded': category_encoded

    }

    return features


# ==========================================
# 4. PREPARE MODEL INPUT
# ==========================================

def prepare_input(text, rating, category):

    features = extract_features(
        text,
        rating,
        category
    )

    input_df = pd.DataFrame([features])

    # Maintain training feature order
    input_df = input_df[feature_columns]

    return input_df


# ==========================================
# 5. HOME PAGE
# ==========================================

@app.route('/')
def home():

    return render_template('index.html')


# ==========================================
# 6. SINGLE REVIEW PREDICTION
# ==========================================

@app.route('/predict', methods=['POST'])
def predict():

    try:

        data = request.get_json()

        if not data:
            return jsonify({
                'error': 'Invalid request.'
            }), 400

        text = data.get('review', '')
        rating = data.get('rating')
        category = data.get('category')

        if not str(text).strip():

            return jsonify({
                'error': 'Please enter a review.'
            }), 400

        if rating is None or category is None:

            return jsonify({
                'error': 'Please select rating and category.'
            }), 400

        features = prepare_input(
            text,
            rating,
            category
        )

        prediction = int(
            model.predict(features)[0]
        )

        probabilities = model.predict_proba(features)[0]

        confidence = float(
            probabilities[prediction] * 100
        )

        result = (
            'Genuine Review'
            if prediction == 1
            else 'Fake Review'
        )

        return jsonify({

            'prediction': result,
            'confidence': round(confidence, 2)

        })

    except Exception as e:

        return jsonify({
            'error': str(e)
        }), 400


# ==========================================
# 7. BULK CSV PREDICTION
# ==========================================

@app.route('/batch_predict', methods=['POST'])
def batch_predict():

    if 'file' not in request.files:

        return "No file uploaded.", 400

    file = request.files['file']

    if file.filename == '':

        return "Please select a CSV file.", 400

    if not file.filename.lower().endswith('.csv'):

        return "Please upload a CSV file.", 400

    try:

        df = pd.read_csv(file)

        required_columns = [
            'text_',
            'rating',
            'category'
        ]

        # Check required columns
        for col in required_columns:

            if col not in df.columns:

                return (
                    f"Missing required column: {col}",
                    400
                )

        if df.empty:

            return "CSV file contains no reviews.", 400

        if df[required_columns].isnull().any().any():

            return (
                "CSV contains missing review, rating, or category values.",
                400
            )

        predictions = []
        confidence_scores = []

        # Predict each review
        for _, row in df.iterrows():

            features = prepare_input(
                row['text_'],
                row['rating'],
                row['category']
            )

            prediction = int(
                model.predict(features)[0]
            )

            probabilities = model.predict_proba(features)[0]

            confidence = float(
                probabilities[prediction] * 100
            )

            result = (
                'Genuine Review'
                if prediction == 1
                else 'Fake Review'
            )

            predictions.append(result)

            confidence_scores.append(
                round(confidence, 2)
            )

        # Add results
        df['Prediction'] = predictions

        df['Confidence'] = confidence_scores

        # Generate downloadable CSV
        output = io.BytesIO()

        df.to_csv(
            output,
            index=False
        )

        output.seek(0)

        return send_file(

            output,

            mimetype='text/csv',

            as_attachment=True,

            download_name='review_predictions.csv'

        )

    except Exception as e:

        return (
            f"Error processing CSV: {str(e)}",
            400
        )


# ==========================================
# 8. RUN APPLICATION
# ==========================================

if __name__ == '__main__':

    app.run(
        debug=True
    )