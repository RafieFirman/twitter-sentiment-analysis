from src.deployment.predictor import get_model
from src.deployment.predictor import predict_sentiment

print("=== INFORMASI MODEL ===")

model = get_model()

print("Pipeline steps:")
print(model.named_steps)

print("\nKelas model:")
print(model.classes_)

print("\nParameter classifier:")

# Sesuaikan nama step jika berbeda
classifier = model.steps[-1][1]

print(classifier)
print(classifier.get_params())

test_cases = [
    "I really love this product, it is amazing!",
    "I hate this product, it is terrible!",
    "This is the worst product I have ever bought.",
    "I am very disappointed with this product.",
    "This product is excellent and wonderful.",
    "I absolutely love it!",
    "The product is bad and useless.",
    "I regret buying this product.",
    "I am not happy with this product.",
    "This is an amazing experience."
]

for tweet in test_cases:
    result = predict_sentiment(tweet)

    print("\nTweet:", tweet)
    print("Processed:", result["processed_text"])
    print("Prediction:", result["sentiment"])
    print(
        "Positive:",
        f"{result['probabilities']['Positive']:.4f}"
    )
    print(
        "Negative:",
        f"{result['probabilities']['Negative']:.4f}"
    )
