# AI Text Classifier

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![AI](https://img.shields.io/badge/AI-Machine%20Learning-orange)

Classify any sentence into sports, technology, or food using a multinomial Naive Bayes classifier trained from scratch — the same algorithm behind classic spam and topic classifiers.

## Features

- Multinomial Naive Bayes implemented from scratch
- Built-in labelled training set (sports / technology / food)
- Log-probability scores shown for every category
- Classify any sentence from the command line

## How to Run

```bash
python3 ai_text_classifier.py
python3 ai_text_classifier.py --text "the chef added fresh herbs to the pasta"
```

No extra packages are needed — Python 3.8+ standard library only. No API keys required.

## Example Output

```
AI Text Classifier (Naive Bayes)
Text: the striker scored a brilliant goal in the match
Predicted category: sports
Scores: {'sports': -35.522, 'technology': -40.467, 'food': -41.688}
```

## Author

**Shabd Vyas** — Junior AI Engineer

- GitHub: [github.com/shabdvyas](https://github.com/shabdvyas)
- Portfolio: [shabdvyas.in](https://shabdvyas.in)
