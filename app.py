
from flask import Flask, render_template
from flask import request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, confusion_matrix

app = Flask(__name__)

# Sample email dataset
emails = [
    ("Your bank account is blocked. Verify your password now.", "Phishing"),
    ("Congratulations you won a free prize. Claim it now.", "Phishing"),
    ("Click here to avoid account suspension.", "Phishing"),
    ("Confirm your bank details to receive your refund.", "Phishing"),
    ("Your payment failed. Update your card details now.", "Phishing"),
    ("You have won a lottery. Send your personal details.", "Phishing"),
    ("Login immediately to restore your account.", "Phishing"),
    ("Verify your identity and provide your password.", "Phishing"),
    ("Your package is waiting. Pay a fee using this link.", "Phishing"),
    ("Security alert. Confirm your login immediately.", "Phishing"),
    ("You are eligible for a guaranteed cash reward.", "Phishing"),
    ("Your subscription expired. Enter payment details.", "Phishing"),
    ("Your account will be deleted unless you verify now.", "Phishing"),
    ("Send your OTP to complete the verification process.", "Phishing"),
    ("Limited time offer. Claim your free gift today.", "Phishing"),
    ("Click this link to unlock your account.", "Phishing"),
    ("Your password expires today. Confirm credentials.", "Phishing"),
    ("Download this attachment to receive your prize.", "Phishing"),
    ("Urgent: Your account needs immediate verification.", "Phishing"),
    ("You have received a suspicious payment request.", "Phishing"),

    ("Hello team, please find the meeting agenda attached.", "Safe"),
    ("Your monthly electricity bill is ready to view.", "Safe"),
    ("Thank you for attending today's online class.", "Safe"),
    ("The project meeting is scheduled for Monday.", "Safe"),
    ("Your order has been successfully delivered.", "Safe"),
    ("Please review the assignment before Friday.", "Safe"),
    ("The college library will remain open tomorrow.", "Safe"),
    ("Here are the notes from yesterday's lecture.", "Safe"),
    ("Your appointment is confirmed for tomorrow.", "Safe"),
    ("Please find the project report attached.", "Safe"),
    ("The team meeting starts at ten in the morning.", "Safe"),
    ("Your monthly statement is now available.", "Safe"),
    ("Thank you for your feedback and suggestions.", "Safe"),
    ("The examination timetable has been published.", "Safe"),
    ("We have received your support request.", "Safe"),
    ("Your course registration is complete.", "Safe"),
    ("Please submit your practical file next week.", "Safe"),
    ("The office will remain closed on Sunday.", "Safe"),
    ("Your order confirmation is attached to this email.", "Safe"),
    ("The training session will begin at nine AM.", "Safe")
]

X = [item[0] for item in emails]
y = [item[1] for item in emails]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

model = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2)
    )),
    ("classifier", LogisticRegression(max_iter=1000))
])

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = round(
    accuracy_score(y_test, predictions) * 100, 2
)

matrix = confusion_matrix(
    y_test,
    predictions,
    labels=["Phishing", "Safe"]
)


@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    email_text = ""

    if request.method == "POST":
        email_text = request.form.get("email", "").strip()

        if email_text:
            prediction = model.predict([email_text])[0]

            probabilities = model.predict_proba([email_text])[0]
            confidence = round(max(probabilities) * 100, 2)

            result = {
                "label": prediction,
                "confidence": confidence
            }

    return render_template(
        "index.html",
        result=result,
        email_text=email_text,
        accuracy=accuracy,
        matrix=matrix.tolist()
    )


if __name__ == "__main__":
    app.run(debug=True)
