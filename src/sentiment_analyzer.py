
import re
from collections import Counter

POSITIVE_WORDS = {
    "great", "fantastic", "excellent", "amazing", "supportive",
    "friendly", "satisfied", "happy", "love", "collaborative",
    "smooth", "perfect", "growth", "good", "solid", "learning",
    "helpful", "appreciated", "motivated", "comfortable", "fair"
}

NEGATIVE_WORDS = {
    "stuck", "heavy", "burnout", "micromanagement", "toxic",
    "unrealistic", "undervalued", "outdated", "disconnected",
    "stagnant", "frustrated", "stress", "pressure", "overwork",
    "micromanage", "criticized", "poor", "bad", "unhappy",
    "worse", "disappointing", "lack", "unfair", "exhausted",
    "demotivated", "unsupported", "difficult"
}

NEGATIONS = {
    "not", "never", "no", "neither", "hardly", "isn't",
    "wasn't", "aren't", "weren't", "don't", "doesn't",
    "didn't", "can't", "couldn't", "won't"
}

CATEGORY_KEYWORDS = {
    "Compensation & Benefits": [
        "salary", "hike", "pay", "compensation", "benefit",
        "commission", "stipend", "bonus"
    ],
    "Career Growth": [
        "promotion", "grow", "growth", "career", "progression",
        "pathway", "stagnant", "advancement", "learning"
    ],
    "Workplace Culture": [
        "culture", "team", "collaborative", "peers", "people",
        "bonding", "atmosphere", "friendly"
    ],
    "Work-Life Balance": [
        "workload", "balance", "hours", "burnout", "life",
        "pressure", "stress", "late", "overtime"
    ],
    "Management & Leadership": [
        "management", "leadership", "manager", "micromanage",
        "executive", "communication", "direction"
    ]
}

STOPWORDS = {
    "the", "and", "for", "are", "was", "were", "with", "this",
    "that", "have", "has", "had", "but", "not", "you", "your",
    "our", "their", "they", "from", "there", "here", "about",
    "into", "very", "really", "been", "being", "can", "could",
    "would", "should", "will", "just", "too", "all", "any",
    "its", "it's", "a", "an", "i", "we", "to", "of", "in",
    "on", "at", "is", "it", "as", "my", "me", "by", "or"
}


def _tokens(text):
    return re.findall(r"[a-z']+", str(text).lower())


def analyze_sentiment(text, api_key=None, model_name=None):
    """
    Lexicon-based sentiment score in the range [-1, 1].
    This is a dictionary method, not an ML or LLM model.
    """
    if not isinstance(text, str) or not text.strip():
        return 0.0

    words = _tokens(text)
    scores = []

    for i, word in enumerate(words):
        score = 0

        if word in POSITIVE_WORDS:
            score = 1
        elif word in NEGATIVE_WORDS:
            score = -1

        if score:
            # Reverse polarity when a negation appears in the
            # preceding three tokens.
            context = words[max(0, i - 3):i]
            if any(token in NEGATIONS for token in context):
                score *= -1

            scores.append(score)

    if not scores:
        return 0.0

    return round(sum(scores) / len(scores), 4)


def categorize_feedback(text):
    if not isinstance(text, str) or not text.strip():
        return ["General"]

    words = set(_tokens(text))
    matches = []

    for category, keywords in CATEGORY_KEYWORDS.items():
        if words.intersection(keywords):
            matches.append(category)

    return matches if matches else ["General"]


def extract_keywords(text, top_n=5):
    if not isinstance(text, str) or not text.strip():
        return []

    words = [
        word for word in _tokens(text)
        if len(word) > 2 and word not in STOPWORDS
    ]

    return [word for word, _ in Counter(words).most_common(top_n)]


def get_action_recommendation(risk_drivers):
    """
    Generates suggestions from explicitly supplied risk-driver labels.
    These are rule-based suggestions, not causal explanations.
    """
    recommendations = []

    driver_text = " ".join(str(x).lower() for x in risk_drivers)

    rules = {
        "satisfaction": (
            "Arrange a confidential discussion to understand job satisfaction concerns."
        ),
        "work-life": (
            "Review workload, working hours, and work-life balance practices."
        ),
        "promotion": (
            "Review career progression opportunities and promotion communication."
        ),
        "salary": (
            "Review compensation concerns using the organization's established process."
        ),
        "sentiment": (
            "Review the employee's feedback in context and offer an appropriate follow-up."
        ),
        "manager": (
            "Review management communication and provide a confidential feedback channel."
        ),
        "overtime": (
            "Review overtime patterns and workload distribution."
        )
    }

    for keyword, recommendation in rules.items():
        if keyword in driver_text:
            recommendations.append(recommendation)

    if not recommendations:
        recommendations.append(
            "No specific recommendation can be generated from the supplied indicators. "
            "Use a confidential, human-led discussion if follow-up is appropriate."
        )

    return list(dict.fromkeys(recommendations))

