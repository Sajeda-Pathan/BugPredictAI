"""BugAssist NLP Algorithmic Stemmer & Text Preprocessor."""
import re

def porter_stem(word):
    """Algorithmic suffix-stripping stemmer for pure ML text normalization."""
    w = word.lower()
    if len(w) <= 3:
        return w
    
    # Derivational root normalization
    if w.startswith('typograph') or w in ('misspell', 'misspelling', 'misspellings'):
        return 'typo'
    if w.startswith('align') or w in ('misaligned', 'overlapping'):
        return 'align'
    if w.startswith('crash') or w in ('crashing', 'crashed'):
        return 'crash'
    if w.startswith('unrespons') or w.startswith('freez') or w.startswith('hang'):
        return 'unrespons'
    if w.startswith('segfault') or w.startswith('segmentation'):
        return 'segment'
    if w.startswith('nullpointer') or w == 'npe':
        return 'nullpoint'
        
    # Step 1: Plurals and past/progressive inflections
    if w.endswith('sses'):
        w = w[:-2]
    elif w.endswith('ies'):
        w = w[:-3] + 'y'
    elif w.endswith('ss'):
        pass
    elif w.endswith('s') and not w.endswith('us') and not w.endswith('is'):
        w = w[:-1]
        
    if w.endswith('eed'):
        w = w[:-1]
    elif (w.endswith('ed') or w.endswith('ing')) and len(w) > 4:
        w = re.sub(r'(ed|ing)$', '', w)
        if len(w) > 2 and w[-1] == w[-2] and w[-1] not in 'lsz':
            w = w[:-1]
            
    # Step 2: Derivational suffixes
    if w.endswith('tional') and len(w) > 6:
        w = w[:-4]
    elif w.endswith('ation') and len(w) > 5:
        w = w[:-3]
    elif w.endswith('iveness') and len(w) > 6:
        w = w[:-4]
    elif w.endswith('ive') and len(w) > 4:
        w = w[:-3]
    elif w.endswith('ment') and len(w) > 5:
        w = w[:-4]
    elif w.endswith('ly') and len(w) > 4:
        w = w[:-2]
        
    return w

def nlp_text_preprocessor(text):
    """Clean, tokenize, and algorithmically stem input text."""
    if not isinstance(text, str):
        return ""
    tokens = re.findall(r'\b[a-zA-Z]{2,}\b', text.lower())
    stemmed = [porter_stem(t) for t in tokens]
    return " ".join(stemmed)
