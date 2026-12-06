"""Diet rules v3 for Pantry Path: is a grocery product vegan, vegetarian, or non-vegetarian?

`evidence` has the same shape Pantry Path's planner uses (from Open Food Facts):
    {'allergens': [...], 'traces': [...], 'complete': bool, 'ingredients_text': str}

Allergen tags are often missing (e.g. tuna with no 'fish' tag), so we check both
the tags and keywords in the ingredients text. Unknown is never guessed as safe.

v2 (Docker lab): the product name is evidence too ("Original Bacon" whose label lists
only the cure). A plant-based marker in the name cancels it ("Veggie Bacon").

v3 (this lab), from v2's mistakes on the *dev* split of 25k OFF products:
  1. More meat and fish words: species like swai, tilapia, cod, clam, bison, veal, duck.
  2. Compound words count: "crabmeat", "porkbelly" contain a meat word.
  3. A label that starts "Cured with ..." lists only the cure, so the product is cured meat.
  4. Plant-sense phrases don't count: "non-dairy butter flavor", "vegan cheese",
     "cheese alternative", "plant-based bacon", "egg-free".
v3 does not read OFF categories: the eval labels come from them, so that would be cheating.
"""
import re

DIETS = ('vegan', 'vegetarian', 'non-vegetarian')

# Allergen tags that reveal an animal source
MEAT_TAGS = {'fish', 'crustaceans', 'molluscs', 'gelatin', 'beef', 'pork', 'chicken'}
ANIMAL_PRODUCT_TAGS = {'milk', 'eggs', 'honey'}

# Ingredient words (singular; plurals are matched too)
MEAT_WORDS = ['meat', 'beef', 'pork', 'chicken', 'turkey', 'lamb', 'bacon', 'ham', 'sausage', 'lard', 'tallow',
              'gelatin', 'gelatine', 'fish', 'tuna', 'salmon', 'swordfish', 'anchovy', 'anchovies', 'sardine',
              'shrimp', 'prawn', 'crab', 'lobster', 'shellfish', 'oyster', 'animal rennet', 'carmine',
              # v3: meats
              'veal', 'venison', 'bison', 'duck', 'goose', 'foie gras', 'rabbit', 'goat meat', 'mutton', 'pastrami',
              'salami', 'pepperoni', 'prosciutto', 'chorizo', 'pancetta', 'bone broth',  # not 'jerky': fruit jerky
              # v3: fish and seafood
              'swai', 'catfish', 'tilapia', 'cod', 'haddock', 'pollock', 'whiting', 'perch', 'sea bass', 'walleye',
              'trout', 'steelhead', 'herring', 'mackerel', 'bonito', 'smelt', 'mahi', 'halibut', 'flounder', 'sole',
              'snapper', 'grouper', 'clam', 'scallop', 'mussel', 'squid', 'calamari', 'octopus', 'conch',
              'crawfish', 'crayfish', 'roe', 'caviar', 'surimi']
# v3: compounds that hide a meat word ("crabmeat", "porkbelly"). Only known endings: an open
# prefix match flagged Finnish "porkkana" (carrot), and 'beef'/'fish' hit "beefsteak tomato", "fishless".
MEAT_PREFIXES = ['crab', 'pork', 'chicken', 'lobster', 'shrimp']
MEAT_COMPOUND = re.compile(r'\b(' + '|'.join(MEAT_PREFIXES) + r')(?:meat|belly|fat|rind|skin|loin|chop|stock|broth)s?\b')
ANIMAL_PRODUCT_WORDS = ['milk', 'cream', 'butter', 'cheese', 'whey', 'casein', 'lactose', 'yogurt', 'ghee',
                        'egg', 'honey']

# Plant phrases that contain an animal word ("peanut butter", "oat milk") and must not count
PLANT_PHRASES = ['peanut butter', 'nut butter', 'almond butter', 'cocoa butter', 'shea butter',
                 'oat milk', 'oatmilk', 'soy milk', 'almond milk', 'coconut milk', 'rice milk', 'coconut cream',
                 # v3
                 'cacao butter', 'seed butter', 'sunflower butter', 'mango butter', 'apple butter', 'cashew milk',
                 'cashew butter', 'hemp milk', 'pea milk', 'duck sauce']
# v3: an animal word next to one of these is a plant-sense use: "non-dairy butter", "vegan cheese",
# "cheese alternative", "plant-based bacon", "egg-free", "meat analog"
# Not 'vegetarian' ("vegetarian fed chicken"), not 'X flavor' ("chicken flavor" is often real chicken).
PLANT_BEFORE = r'(?:vegan|non[- ]?dairy|dairy[- ]free|plant[- ]based|meatless|meat[- ]free|veggie)'
PLANT_AFTER = r'(?:alternative|substitute|analog|analogue|replacer)'
# "X free" / "X-free" never removes a meat word: "Beef free of added hormones" and "Chicken free range"
# are real meat (found in code review). "Meat-free burger" is still removed by PLANT_BEFORE.
_SINGLE_MEAT_WORDS = '|'.join(re.escape(w) for w in MEAT_WORDS if ' ' not in w)
PLANT_SENSE = re.compile(r'\b' + PLANT_BEFORE + r'\s+[a-z]+(?:\s+flavou?r)?'  # vegan butter (flavor)
                         r'|\b[a-z]+\s+' + PLANT_AFTER + r's?\b'              # cheese alternative
                         r'|\b(?!(?:' + _SINGLE_MEAT_WORDS + r')(?:s|es)?[- ]free\b)[a-z]+[- ]free\b')  # egg-free
CURED_WITH = re.compile(r'^\W*(?:ingredients?\s*:\s*)?cured with\b')

# Name words that mean "this is a plant-based version", so a meat word in the name doesn't count
PLANT_NAME_MARKERS = ['vegan', 'vegetarian', 'veggie', 'plant-based', 'plant based', 'meatless', 'meat-free',
                      'meat free', 'imitation', 'faux', 'mock',
                      # v3
                      "chik'n", 'chik’n', 'alternative', 'substitute']


def clean(text):
    """Lower-case and drop plant-sense phrases, so their animal words don't count."""
    text = text.lower()
    for phrase in PLANT_PHRASES:
        text = text.replace(phrase, ' ')
    text = re.sub(r'\b(?:duck|quail|goose)\s+(eggs?)\b', r'\1', text)  # duck eggs are eggs, not duck
    return PLANT_SENSE.sub(' ', text)


def find_words(text, words):
    """Return the words from `words` that appear in cleaned `text` as whole words (plural 's' allowed)."""
    text = clean(text)
    return [w for w in words if re.search(r'\b' + re.escape(w) + r'(?:s|es)?\b', text)]


def find_compounds(text):
    """Meat prefixes glued to another word ("crabmeat"), which whole-word matching misses."""
    return sorted(set(MEAT_COMPOUND.findall(clean(text))))


def unique(names):
    """Drop repeats, treating singular and plural as the same ('eggs' tag + 'egg' word -> 'eggs')."""
    seen, out = set(), []
    for name in names:
        if name.rstrip('s') not in seen:
            seen.add(name.rstrip('s'))
            out.append(name)
    return out


def meat_in_name(name):
    """Return the meat words in a product name, or [] if the name says it is plant-based."""
    lowered = (name or '').lower()
    if any(marker in lowered for marker in PLANT_NAME_MARKERS):
        return []
    return find_words(lowered, MEAT_WORDS)


def classify(evidence, name=None):
    """Classify a product. Returns (diet, reason), where diet is one of DIETS or 'unknown'.

    `name` is optional; when given, a meat word in it counts as evidence (see module docstring).
    """
    if not evidence.get('complete') or not evidence.get('ingredients_text', '').strip():
        return 'unknown', 'Incomplete ingredient evidence'
    tags = set(evidence.get('allergens', []))
    text = evidence['ingredients_text']

    meat = sorted(tags & MEAT_TAGS) + find_words(text, MEAT_WORDS) + find_compounds(text)
    if meat:
        return 'non-vegetarian', 'Contains ' + ', '.join(unique(meat))
    if CURED_WITH.match(text.lower()):
        return 'non-vegetarian', 'Label lists only the cure ("Cured with ..."): cured meat'
    named = meat_in_name(name)
    if named:
        return 'non-vegetarian', 'Name says ' + ', '.join(unique(named)) + ' (not in the ingredients list)'
    animal = sorted(tags & ANIMAL_PRODUCT_TAGS) + find_words(text, ANIMAL_PRODUCT_WORDS)
    if animal:
        return 'vegetarian', 'Contains ' + ', '.join(unique(animal))

    # Traces ("may contain") are cross-contact, not ingredients: still vegan, but say so
    trace_animal = sorted(set(evidence.get('traces', [])) & (MEAT_TAGS | ANIMAL_PRODUCT_TAGS))
    if trace_animal:
        return 'vegan', 'No animal ingredients; may contain traces of ' + ', '.join(trace_animal)
    return 'vegan', 'No animal ingredients found'


def fits_diet(diet, evidence, name=None):
    """Can a user on `diet` eat this product? Returns (allowed, reason)."""
    if diet not in DIETS:
        return False, f'Cannot assess diet: {diet}'
    if diet == 'non-vegetarian':
        return True, 'No diet restriction'
    product_diet, reason = classify(evidence, name)
    if product_diet == 'unknown':
        return False, 'Withheld: ' + reason
    allowed = product_diet == 'vegan' or (diet == 'vegetarian' and product_diet == 'vegetarian')
    return allowed, reason
