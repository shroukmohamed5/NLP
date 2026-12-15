"""Text preprocessing shared by the notebook and the Streamlit app."""
import html
import re

import contractions
import emoji
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

for resource in ("stopwords", "wordnet"):
    try:
        nltk.data.find(f"corpora/{resource}")
    except LookupError:
        nltk.download(resource, quiet=True)

NEGATIONS = {"not", "no", "nor", "never"}
STOPWORDS = set(stopwords.words("english")) - NEGATIONS
LEMMATIZER = WordNetLemmatizer()


def fix_encoding(text):
    """Repair apostrophes broken by the ISO-8859-1 file and normalise curly quotes."""
    text = str(text)
    for bad in ("\u00e2\u0080\u0099", "\u0092", "\u0091", "\u2019", "\u2018"):
        text = text.replace(bad, "'")
    return re.sub(r"[\u0080-\u009f\u00c2\u00e2\ufffd]", " ", text)


def clean_for_transformer(text):
    text = html.unescape(fix_encoding(text))
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def clean_text(text):
    text = html.unescape(fix_encoding(text)).lower()           # lowercase
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)          # URLs
    text = re.sub(r"<[^>]+>", " ", text)                       # HTML tags
    text = re.sub(r"@\w+", " ", text)                          # mentions
    text = emoji.demojize(text, delimiters=(" ", " ")).replace("_", " ")  # emojis -> words
    text = contractions.fix(text).lower()                      # don't -> do not
    text = text.replace("cannot", "can not")
    text = text.replace("#", " ")                              # keep the hashtag word
    text = re.sub(r"[^a-z\s]", " ", text)                      # numbers and punctuation
    tokens = text.split()                                      # tokenise, drop extra spaces
    tokens = [t for t in tokens if t not in STOPWORDS and (len(t) > 1)]
    tokens = [LEMMATIZER.lemmatize(t) if len(t) > 3 else t for t in tokens]
    return " ".join(tokens)
