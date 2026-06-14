from src.naive_bayes import MultinomialNaiveBayes
from src.preprocessing import preprocess


def test_model_learns_simple_spam_terms():
    messages = [
        "see you at the meeting",
        "dinner at home tonight",
        "free prize claim now",
        "winner claim cash prize",
    ]
    labels = [0, 0, 1, 1]
    tokens = [preprocess(message) for message in messages]

    model = MultinomialNaiveBayes(alpha=1.0).fit(tokens, labels)

    assert model.predict([preprocess("claim your free cash prize")])[0] == 1
    assert model.predict([preprocess("see you at dinner")])[0] == 0

