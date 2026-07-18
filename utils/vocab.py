"""
Shared vocabulary for the indexer's attribute tagger and the retriever's query
parser. Keeping this in one place is what lets "red" mean the same thing whether
it's coming out of a zero-shot classifier at index time or a regex parse at query
time -- their outputs have to live in the same label space to be compared.
"""

# Colors are kept as coarse, perceptually-distinct buckets rather than every CSS
# color name. Fine hue disambiguation (navy vs black, teal vs blue) is a known
# precision limiter -- see "Future work" in the write-up.
COLORS = [
    "red", "orange", "yellow", "green", "blue", "navy", "purple", "pink",
    "brown", "beige", "white", "black", "grey", "silver", "gold",
]

# Garment categories, grouped loosely by how the assignment describes them
# (formal / casual / outerwear), plus accessories that show up in the eval
# queries (e.g. "tie").
GARMENT_TYPES = {
    "formal": ["blazer", "suit jacket", "button-down shirt", "dress shirt", "tie", "dress", "trousers", "pencil skirt"],
    "casual": ["hoodie", "t-shirt", "jeans", "shorts", "sneakers", "casual shirt"],
    "outerwear": ["raincoat", "trench coat", "denim jacket", "puffer jacket", "coat", "parka"],
    # Generic/bare terms that show up in free-form queries but aren't specific
    # enough to sort into one bucket above -- kept separate so the formal/
    # casual/outerwear grouping above stays meaningful for prompt templating.
    "generic": ["shirt", "pants", "jacket", "skirt", "sweater"],
}
ALL_GARMENTS = [g for group in GARMENT_TYPES.values() for g in group]

PATTERNS = ["solid", "striped", "plaid", "floral", "polka dot", "checked"]

# Context/environment vocabulary -- this is what stays in the "free text" branch
# of the query and goes straight to CLIP's text encoder, since CLIP is already
# good at whole-scene semantics; we don't try to hand-parse it into slots.
ENVIRONMENTS = [
    "office", "modern office", "urban street", "city street", "park",
    "park bench", "home", "living room", "cafe", "outdoors",
]

STYLE_VIBES = [
    "professional", "business attire", "formal setting", "casual weekend",
    "streetwear", "athleisure", "smart casual",
]


def color_garment_prompt(color: str, garment: str) -> str:
    """Prompt template used for zero-shot CLIP classification of a garment crop."""
    return f"a photo of a {color} {garment}"


def garment_only_prompt(garment: str) -> str:
    return f"a photo of a {garment}"


def is_known_color(token: str) -> bool:
    return token.lower() in COLORS


def is_known_garment(token: str) -> bool:
    return token.lower() in ALL_GARMENTS
