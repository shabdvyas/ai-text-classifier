"""AI Text Classifier — multinomial Naive Bayes text classifier trained from
scratch on a small built-in dataset. Stdlib only, no API keys."""
import argparse, math, re
from collections import Counter, defaultdict

TRAIN = [
    ("sports", "the team won the championship match with a great goal"),
    ("sports", "the football player scored two goals in the final game"),
    ("sports", "the cricket match ended with a thrilling victory for the home team"),
    ("technology", "the new smartphone has a faster processor and better camera"),
    ("technology", "artificial intelligence software can learn from data and images"),
    ("technology", "the computer update fixes bugs and improves battery performance"),
    ("food", "this recipe needs fresh tomatoes garlic and olive oil"),
    ("food", "the restaurant serves delicious pasta with cheese and herbs"),
    ("food", "baking bread at home takes flour yeast water and patience"),
    ("food", "the chef cooked delicious pasta with fresh herbs and cheese"),
    ("food", "fresh herbs and garlic make this pasta recipe taste amazing"),
    ("food", "the chef added salt pepper and herbs to the soup"),
]

def tokenize(text):
    return re.findall(r"[a-z]+", text.lower())

class NaiveBayes:
    def __init__(self):
        self.word_counts = defaultdict(Counter); self.class_counts = Counter(); self.vocab = set()
    def fit(self, data):
        for label, text in data:
            self.class_counts[label] += 1
            words = tokenize(text); self.word_counts[label].update(words); self.vocab.update(words)
        self.total = sum(self.class_counts.values())
    def predict(self, text):
        words = tokenize(text); scores = {}
        for label in self.class_counts:
            logp = math.log(self.class_counts[label] / self.total)
            total_words = sum(self.word_counts[label].values())
            for w in words:
                logp += math.log((self.word_counts[label][w] + 1) / (total_words + len(self.vocab)))
            scores[label] = round(logp, 3)
        best = max(scores, key=scores.get)
        return best, scores

def main():
    p = argparse.ArgumentParser(description="AI Text Classifier (Naive Bayes)")
    p.add_argument("--text", default="the striker scored a brilliant goal in the match")
    args = p.parse_args()
    clf = NaiveBayes(); clf.fit(TRAIN)
    label, scores = clf.predict(args.text)
    print("AI Text Classifier (Naive Bayes)")
    print(f"Text: {args.text}")
    print(f"Predicted category: {label}")
    print(f"Scores: {scores}")

if __name__ == "__main__":
    main()
