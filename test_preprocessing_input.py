
from src.preprocessing.text_preprocessing import preprocess_text

test_cases = [
    "I love this product!",
    "@john I love this product!",
    "I love this product! #Amazing",
    "#WorstProductEver This is terrible!",
    "@brandname This product is amazing! #Recommended",
    "I hate this service!!! https://example.com",
    "I don't like this product at all! #Disappointed",
    "The product is good 😊 #Recommended",
]

for index, text in enumerate(test_cases, start=1):
    result = preprocess_text(text, return_steps=True)

    print(f"\nTEST CASE {index}")
    print("Original       :", text)
    print("Clean Text     :", result["clean_text"])
    print("Tokens         :", result["tokens"])
    print("Without Stopword:", result["tokens_no_stopwords"])
    print("Stemmed        :", result["tokens_stemmed"])
    print("Processed Text :", result["processed_text"])
