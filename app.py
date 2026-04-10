import random
import re
import gradio as gr
from transformers import pipeline

# Load transformer pipelines
sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

classifier = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli"
)

CANDIDATE_LABELS = [
    "creative",
    "ambitious",
    "organized",
    "stressed",
    "playful",
    "curious",
    "social",
    "introverted",
    "confident",
    "chaotic",
    "thoughtful",
    "hardworking"
]

def clean_text(text: str) -> str:
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text

def get_sentiment(text: str):
    result = sentiment_pipeline(text[:512])[0]
    return result["label"], float(result["score"])

def get_top_traits(text: str, top_k: int = 3):
    result = classifier(text[:512], CANDIDATE_LABELS, multi_label=True)

    pairs = list(zip(result["labels"], result["scores"]))
    pairs.sort(key=lambda x: x[1], reverse=True)

    return pairs[:top_k]

def build_personality_summary(traits, sentiment_label):
    trait_names = [label for label, _ in traits]
    top_score = traits[0][1]

    sentiment_text = {
        "POSITIVE": "The writing style appears generally positive and optimistic.",
        "NEGATIVE": "The writing style reflects a more negative or tense emotional tone."
    }.get(sentiment_label, "The emotional tone appears mixed or neutral.")

    summary = (
        f"{sentiment_text} "
        f"The strongest predicted personality-style traits are "
        f"{', '.join(trait_names[:-1])}"
        f"{', and ' if len(trait_names) > 1 else ''}{trait_names[-1]}."
    )

    if top_score > 0.9:
        summary += " The model shows high confidence in the dominant trait prediction."
    elif top_score > 0.75:
        summary += " The model shows moderate confidence in the detected traits."
    else:
        summary += " The predictions indicate more balanced or uncertain traits."

    if "creative" in trait_names and "thoughtful" in trait_names:
        summary += " This suggests an imaginative and reflective individual."
    elif "ambitious" in trait_names and "hardworking" in trait_names:
        summary += " This suggests a goal-oriented individual with strong discipline."
    elif "stressed" in trait_names and "chaotic" in trait_names:
        summary += " This suggests a determined individual potentially under pressure."
    elif "social" in trait_names and "playful" in trait_names:
        summary += " This suggests an energetic and engaging personality."
    else:
        summary += " Overall, the text presents a distinct and coherent personal profile."

    return summary

def generate_roast(traits, sentiment_label):
    trait_names = [label for label, _ in traits]

    roasts = [
        "You sound like someone who has big plans and at least 23 unfinished ones.",
        "Your vibe is very 'I can handle it' even though the situation is clearly handling you.",
        "You seem smart, ambitious, and one minor inconvenience away from dramatic background music.",
        "You give off main-character energy, but the character definitely skipped sleep.",
        "You seem like the type to write a to-do list just to feel productive."
    ]

    if "organized" in trait_names:
        roasts.append("You seem organized enough to plan everything and chaotic enough to ignore the plan.")
    if "creative" in trait_names:
        roasts.append("You seem creative, which probably means you enjoy making simple things unnecessarily complex.")
    if "stressed" in trait_names:
        roasts.append("This text has strong 'running on caffeine and deadlines' energy.")
    if "ambitious" in trait_names:
        roasts.append("You sound ambitious in a way that makes relaxing feel illegal.")
    if "chaotic" in trait_names:
        roasts.append("Your life sounds like it has at least 15 tabs open at all times.")
    if sentiment_label == "POSITIVE":
        roasts.append("You sound so optimistic that stress might just turn into a motivational speech.")

    return random.choice(roasts)

def generate_compliment(traits):
    trait_names = [label for label, _ in traits]

    compliments = [
        "You come across as interesting and self-aware.",
        "Your writing reflects a clear and expressive personality.",
        "You seem thoughtful and engaging.",
        "Your text gives a strong and memorable impression."
    ]

    if "hardworking" in trait_names:
        compliments.append("You appear dedicated and persistent, which is a valuable trait.")
    if "creative" in trait_names:
        compliments.append("Your creativity stands out clearly.")
    if "curious" in trait_names:
        compliments.append("You show a strong inclination toward learning and exploration.")
    if "social" in trait_names:
        compliments.append("You come across as approachable and engaging.")
    if "thoughtful" in trait_names:
        compliments.append("You seem reflective and insightful.")

    return random.choice(compliments)

def format_traits(traits):
    return "\n".join([f"{label} ({score:.3f})" for label, score in traits])

def analyze_text(user_text: str):
    user_text = clean_text(user_text)

    if not user_text:
        return "Please enter some text.", "", "", "", ""

    sentiment_label, sentiment_score = get_sentiment(user_text)
    top_traits = get_top_traits(user_text)

    sentiment_output = f"{sentiment_label} (confidence: {sentiment_score:.3f})"
    traits_output = format_traits(top_traits)
    summary_output = build_personality_summary(top_traits, sentiment_label)
    roast_output = generate_roast(top_traits, sentiment_label)
    compliment_output = generate_compliment(top_traits)

    return (
        sentiment_output,
        traits_output,
        summary_output,
        roast_output,
        compliment_output
    )

demo = gr.Interface(
    fn=analyze_text,
    inputs=gr.Textbox(
        lines=8,
        placeholder="Write a paragraph about yourself, your habits, hobbies, or goals..."
    ),
    outputs=[
        gr.Textbox(label="Sentiment"),
        gr.Textbox(label="Top Predicted Personality-Style Traits"),
        gr.Textbox(label="Interpretation"),
        gr.Textbox(label="Roast"),
        gr.Textbox(label="Compliment")
    ],
    title="Transformer-Based Text Analysis and Personality Interpretation",
    description="Analyze input text using transformer-based sentiment analysis and zero-shot classification, then receive an interpretation and generated feedback.",
    examples=[
        ["I enjoy planning my schedule, setting goals, and staying productive, although I sometimes stress about doing everything perfectly."],
        ["I love creative projects, learning new technologies, and exploring ideas even when I am busy."],
        ["I like gaming, music, and spending time with friends, but deadlines always make things stressful."]
    ]
)

if __name__ == "__main__":
    demo.launch()