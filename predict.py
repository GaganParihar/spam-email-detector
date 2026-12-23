import joblib

# Load model
model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# User input
message = input("Enter your email message: ")

# Convert text into numbers
message_vector = vectorizer.transform([message])

# Predict
result = model.predict(message_vector)
print("Email Category:", result[0])