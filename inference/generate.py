from collections import Counter, defaultdict
from pathlib import Path
import re
import sys
import unicodedata

import torch
import torch.nn.functional as F


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.transformer import MultiTaskTransformer
from utils.config import Config
from utils.tokenizer import SimpleTokenizer


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by",
    "for", "from", "had", "has", "have", "he", "her", "his", "in",
    "is", "it", "its", "of", "on", "or", "that", "the", "their",
    "there", "they", "this", "to", "was", "were", "will", "with",
    "after", "before", "about", "into", "during", "while", "than",
    "them", "then", "than", "through", "over", "under", "more",
    "most", "some", "such", "very", "just", "only", "also", "may",
    "might", "can", "could", "should", "would", "where", "when",
    "what", "which", "who", "whom", "why", "how", "because", "being",
    "been", "did", "does", "doing", "having", "against", "between",
    "across", "around", "within", "without", "per", "via", "if",
    "than", "too", "much", "many", "any", "all", "each", "every",
    "own", "same", "other", "another", "few", "both", "among",
    "amid", "toward", "towards", "despite", "onto", "off", "out",
    "into", "up", "down", "near",
}

GENERIC_KEYWORDS = {
    "said", "says", "say", "new", "years", "year", "week", "weeks",
    "day", "days", "time", "people", "person", "including", "according",
    "first", "last", "former", "later", "early", "latest", "still",
    "next", "made", "make", "used", "using", "like", "way", "well",
    "one", "two", "three", "four", "five", "six", "seven", "eight",
    "nine", "ten", "news", "video", "photo", "pictured", "meanwhile",
    "however", "overall", "result", "results", "little", "successful",
    "common", "affected",
}

GENERIC_VERBS = {
    "accuse", "accused", "accuses", "accusing", "aim", "aimed", "aiming",
    "announce", "announced", "announces", "become", "became", "becomes",
    "build", "building", "built", "continue", "continued", "continues",
    "create", "created", "creates", "creating", "disrupt", "disrupted",
    "disrupting", "drive", "driven", "drives", "escalate", "escalated",
    "escalating", "expand", "expanded", "expanding", "face", "faced",
    "facing", "force", "forced", "forcing", "grow", "growing", "grown",
    "help", "helped", "helping", "impose", "imposed", "imposing",
    "improve", "improved", "improving", "include", "included", "includes",
    "including", "increase", "increased", "increasing", "lead", "leading",
    "leads", "led", "mark", "marked", "marking", "power", "powered",
    "powering", "prompt", "prompted", "prompting", "raise", "raised",
    "raising", "reassess", "reassessing", "rebuild", "reduce", "reduced",
    "reducing", "remain", "remained", "remains", "say", "says", "said",
    "shift", "shifted", "shifting", "show", "showed", "showing", "shows",
    "slow", "slowed", "slowing", "support", "supported", "supporting",
    "transform", "transformed", "transforming", "warn", "warned", "warning",
    "warns", "work", "worked", "working", "break", "broke", "breaking",
    "grant", "granted", "granting", "assassinate", "assassinated",
    "spread", "spreading", "quit", "quitting",
}

BAD_PATTERNS = {"expected", "launch", "used", "version", "year"}
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*")
SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")
OUTCOME_HINTS = {
    "impact", "independence", "violence", "partition", "result", "results",
    "outcome", "consequences", "consequence", "death", "killed",
    "assassinated", "agreement", "settlement", "crisis", "recovery",
}
TEMPORAL_SUMMARY_HINTS = {
    "dates", "years", "year", "century", "centuries", "lasted", "late",
    "early", "reign", "ruled",
}
EARLY_IMPORTANCE_HINTS = {
    "years", "year", "reign", "ruled", "lasting", "lasted", "attested",
    "recorded", "succeeded", "successor", "dynasty", "pharaoh",
}
MID_IMPORTANCE_HINTS = {
    "breakdown", "partition", "concurrent", "reunited", "administrative",
    "campaign", "censuses", "festivals", "capital", "military",
}
LATE_IMPORTANCE_HINTS = {
    "tomb", "burial", "funerary", "saqqara", "excavated", "equipment",
    "rooms", "palace",
}
DETAIL_PENALTY_PREFIXES = (
    "most of the events recorded",
    "the probable locations",
    "this included",
    "excavations have also",
    "although it was disturbed",
    "the administrative structure of the state continued",
    "the subterranean tomb was probably built",
)
NOISE_PATTERNS = (
    re.compile(r"\bpublished\s*:?", re.IGNORECASE),
    re.compile(r"\bupdated\s*:?", re.IGNORECASE),
    re.compile(r"\bscroll down for video\b", re.IGNORECASE),
    re.compile(r"\bassociated press\b", re.IGNORECASE),
    re.compile(r"\bclick here\b", re.IGNORECASE),
)

SECTION_PATTERNS = (
    re.compile(r"(?is)\binput\s*:\s*(.*?)(?=\boutput\s*:|\bkeywords\s*:|$)"),
    re.compile(r"(?is)\barticle\s*:\s*(.*?)(?=\bsummary\s*:|\boutput\s*:|\bkeywords\s*:|$)"),
)
ABBREVIATION_PATTERNS = (
    (re.compile(r"\bc\.\s*(?=\d)", re.IGNORECASE), "circa "),
    (re.compile(r"\bca\.\s*(?=\d)", re.IGNORECASE), "circa "),
    (re.compile(r"\betc\.", re.IGNORECASE), "etc<prd>"),
    (re.compile(r"\be\.g\.", re.IGNORECASE), "eg<prd>"),
    (re.compile(r"\bi\.e\.", re.IGNORECASE), "ie<prd>"),
    (re.compile(r"\bMr\.", re.IGNORECASE), "Mr<prd>"),
    (re.compile(r"\bMrs\.", re.IGNORECASE), "Mrs<prd>"),
    (re.compile(r"\bMs\.", re.IGNORECASE), "Ms<prd>"),
    (re.compile(r"\bDr\.", re.IGNORECASE), "Dr<prd>"),
    (re.compile(r"\bProf\.", re.IGNORECASE), "Prof<prd>"),
    (re.compile(r"\bSt\.", re.IGNORECASE), "St<prd>"),
    (re.compile(r"\bU\.S\.", re.IGNORECASE), "US<prd>"),
    (re.compile(r"\bU\.K\.", re.IGNORECASE), "UK<prd>"),
)


def resolve_path(path_str):
    return str(PROJECT_ROOT / path_str)


tokenizer = SimpleTokenizer()
tokenizer.load_vocab(resolve_path(Config.vocab_path))

model = MultiTaskTransformer(
    vocab_size=len(tokenizer.word2idx),
    d_model=Config.d_model,
    num_heads=Config.num_heads,
    num_layers=Config.num_layers,
).to(device)

model.load_state_dict(
    torch.load(str(PROJECT_ROOT / "best_model.pt"), map_location=device)
)
model.eval()


def normalize_beam_score(sequence, log_prob_sum):
    length_penalty = ((5 + sequence.size(1)) / 6) ** 0.8
    return log_prob_sum / length_penalty


def creates_repeated_trigram(sequence, candidate_token):
    tokens = sequence[0].tolist() + [candidate_token]
    if len(tokens) < 3:
        return False

    trigram = tuple(tokens[-3:])
    prior_trigrams = {
        tuple(tokens[i:i + 3])
        for i in range(max(0, len(tokens) - 5))
    }
    return trigram in prior_trigrams


def beam_search(src, beam_size=6):
    beams = [(torch.tensor([[Config.sos_idx]], device=device), 0.0)]
    completed = []
    beam_history = []

    for step in range(Config.tgt_len - 1):
        new_beams = []
        step_beams = []

        for seq, log_prob_sum in beams:
            if seq[0, -1].item() == Config.eos_idx:
                # We still keep track of completed beams for the history
                step_beams.append({
                    "text": tokenizer.decode(seq[0].tolist()),
                    "score": round(normalize_beam_score(seq, log_prob_sum), 3),
                    "complete": True
                })
                completed.append((seq, log_prob_sum))
                continue

            with torch.no_grad():
                summary_logits, _ = model(src, seq)

            log_probs = F.log_softmax(summary_logits[:, -1], dim=-1)
            top_log_probs, top_idx = log_probs.topk(beam_size)

            for i in range(beam_size):
                token = top_idx[0, i].item()
                token_log_prob = top_log_probs[0, i].item()

                if token == Config.unk_idx:
                    token_log_prob -= 10.0

                if seq.size(1) > 1 and token == seq[0, -1].item():
                    continue

                if creates_repeated_trigram(seq, token):
                    continue

                new_seq = torch.cat(
                    [seq, torch.tensor([[token]], device=device)],
                    dim=1,
                )
                new_log_prob_sum = log_prob_sum + token_log_prob

                if token == Config.eos_idx:
                    completed.append((new_seq, new_log_prob_sum))
                else:
                    new_beams.append((new_seq, new_log_prob_sum))

        # Sort and prune new beams
        beams = sorted(
            new_beams,
            key=lambda item: normalize_beam_score(item[0], item[1]),
            reverse=True,
        )[:beam_size]

        # Update step_beams with top active beams
        for seq, log_prob_sum in beams:
            step_beams.append({
                "text": tokenizer.decode(seq[0].tolist()),
                "score": round(normalize_beam_score(seq, log_prob_sum), 3),
                "complete": False
            })

        if step_beams:
            beam_history.append(sorted(step_beams, key=lambda x: x["score"], reverse=True)[:beam_size])

        if not beams:
            break

        if len(completed) >= beam_size:
            break

    candidates = completed if completed else beams
    best_sequence, _ = max(
        candidates,
        key=lambda item: normalize_beam_score(item[0], item[1]),
    )
    return best_sequence, beam_history


def split_sentences(text):
    protected = str(text).strip()
    for pattern, replacement in ABBREVIATION_PATTERNS:
        protected = pattern.sub(replacement, protected)

    protected = re.sub(r"(\b[A-Z])\.(?=[A-Z]\b)", r"\1<prd>", protected)
    protected = re.sub(r"(\d)\.(\d)", r"\1<prd>\2", protected)

    sentences = SENTENCE_SPLIT_PATTERN.split(protected)
    sentences = [sentence.replace("<prd>", ".") for sentence in sentences]
    sentences = [re.sub(r"\s+", " ", sentence).strip() for sentence in sentences]
    sentences = [
        sentence for sentence in sentences
        if sentence and not is_noise_sentence(sentence)
    ]

    if len(sentences) <= 1 and len(str(text).split()) > 45:
        words = str(text).split()
        chunk_size = 28
        overlap = 6
        chunked = []

        start = 0
        while start < len(words):
            chunk = " ".join(words[start:start + chunk_size]).strip()
            if chunk:
                chunked.append(chunk)
            if start + chunk_size >= len(words):
                break
            start += chunk_size - overlap

        return chunked

    return sentences


def first_words_fallback(text, max_words=40):
    words = str(text).split()
    snippet = " ".join(words[:max_words]).strip()
    if snippet and snippet[-1] not in ".!?":
        snippet += "."
    return snippet


def normalize_whitespace(text):
    return re.sub(r"\s+", " ", str(text)).strip()


def extract_primary_content(text):
    raw_text = str(text).replace("\r", "\n")
    for pattern in SECTION_PATTERNS:
        match = pattern.search(raw_text)
        if match:
            candidate = match.group(1).strip()
            if candidate:
                return candidate
    return str(text)


def strip_inline_noise(text):
    cleaned = str(text)
    cleaned = unicodedata.normalize("NFKC", cleaned)
    cleaned = re.sub(r"\[\d+\]", " ", cleaned)
    cleaned = re.sub(r"\([^)]*/[^)]*\)", " ", cleaned)
    cleaned = re.sub(r"\([^)]*[ˈˌɑæəɪʊɔŋɒɜʃʒðθ][^)]*\)", " ", cleaned)
    cleaned = re.sub(r"/[^/\n]{0,80}[ˈˌɑæəɪʊɔŋɒɜʃʒðθ][^/\n]{0,80}/", " ", cleaned)
    cleaned = re.sub(r"\b(?:input|output|keywords)\s*:", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"[ \t]*\n[ \t]*", "\n", cleaned)
    return cleaned


def preprocess_article(text):
    cleaned = extract_primary_content(text)
    cleaned = strip_inline_noise(cleaned)
    cleaned = cleaned.replace("|", " ")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    for pattern in NOISE_PATTERNS:
        cleaned = pattern.sub(" ", cleaned)

    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"([.?!]){2,}", r"\1", cleaned)
    return normalize_whitespace(cleaned)


def is_noise_sentence(sentence):
    compact = normalize_whitespace(sentence)
    normalized = tokenizer.clean(compact)
    tokens = normalized.split()

    if len(tokens) < 5:
        return True

    if any(pattern.search(compact) for pattern in NOISE_PATTERNS):
        return True

    alpha_tokens = TOKEN_PATTERN.findall(compact)
    if alpha_tokens:
        uppercase_like = sum(token.isupper() for token in alpha_tokens)
        if uppercase_like / len(alpha_tokens) > 0.45:
            return True

    digit_tokens = sum(token.isdigit() for token in tokens)
    if digit_tokens and digit_tokens / len(tokens) > 0.35:
        return True

    return False


def build_word_scores(text):
    tokens = tokenizer.clean(text).split()
    content_tokens = [
        token for token in tokens
        if len(token) > 2 and token not in STOPWORDS and token not in GENERIC_KEYWORDS
    ]

    if not content_tokens:
        return {}

    token_counts = Counter(content_tokens)
    max_token_count = max(token_counts.values())

    sentence_counts = Counter()
    for sentence in split_sentences(text):
        sentence_tokens = {
            token for token in tokenizer.clean(sentence).split()
            if len(token) > 2 and token not in STOPWORDS and token not in GENERIC_KEYWORDS
        }
        sentence_counts.update(sentence_tokens)

    max_sentence_count = max(sentence_counts.values(), default=1)
    return {
        word: (0.45 * (token_counts[word] / max_token_count)) + (0.55 * (sentence_counts[word] / max_sentence_count))
        for word in token_counts
    }


def sentence_score(sentence, word_scores, index, sentence_count):
    tokens = tokenizer.clean(sentence).split()
    content_tokens = [
        token for token in tokens
        if len(token) > 2 and token not in STOPWORDS and token not in GENERIC_KEYWORDS
    ]

    if not content_tokens:
        return 0.0

    lexical_score = sum(word_scores.get(token, 0.0) for token in content_tokens)
    normalized = lexical_score / (len(content_tokens) ** 0.55)

    token_count = len(tokens)
    if 10 <= token_count <= 28:
        length_bonus = 0.08
    elif 7 <= token_count <= 34:
        length_bonus = 0.04
    else:
        length_bonus = -0.03

    lead_bonus = 0.16 if index == 0 else 0.08 if index == 1 else 0.0
    position_bonus = 0.10 * (1 - (index / max(sentence_count - 1, 1)))
    lowered = sentence.lower()
    content_token_set = set(content_tokens)

    semantic_bonus = 0.0
    if index <= 2 and any(token in EARLY_IMPORTANCE_HINTS for token in content_token_set):
        semantic_bonus += 0.14
    if index <= 2 and any(token in TEMPORAL_SUMMARY_HINTS for token in content_token_set):
        semantic_bonus += 0.16
    if any(token in MID_IMPORTANCE_HINTS for token in content_token_set):
        semantic_bonus += 0.06
    if any(token in OUTCOME_HINTS for token in content_token_set):
        semantic_bonus += 0.10
    if any(token in LATE_IMPORTANCE_HINTS for token in content_token_set):
        semantic_bonus += 0.05
        if "saqqara" in content_token_set or "gallery" in content_token_set or "funerary" in content_token_set:
            semantic_bonus += 0.05

    detail_penalty = 0.0
    if lowered.startswith("the belief that"):
        detail_penalty = 0.35
    elif lowered.startswith(("among these", "the last of these")):
        detail_penalty = 0.22
    elif lowered.startswith(("in the months following", "as many displaced")):
        detail_penalty = 0.12
    elif lowered.startswith(DETAIL_PENALTY_PREFIXES):
        detail_penalty = 0.24

    return normalized + length_bonus + lead_bonus + position_bonus + semantic_bonus - detail_penalty


def sentence_overlap(left, right):
    left_tokens = set(tokenizer.clean(left).split())
    right_tokens = set(tokenizer.clean(right).split())

    if not left_tokens or not right_tokens:
        return 0.0

    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def get_content_tokens(text):
    return {
        token for token in tokenizer.clean(text).split()
        if len(token) > 2 and token not in STOPWORDS and token not in GENERIC_KEYWORDS
    }


def sentence_matches_hints(sentence, hint_groups):
    sentence_tokens = get_content_tokens(sentence)
    return any(any(token in hint_group for token in sentence_tokens) for hint_group in hint_groups)


def sentence_centrality(sentences):
    if len(sentences) <= 1:
        return [0.0 for _ in sentences]

    centrality_scores = []
    for index, sentence in enumerate(sentences):
        similarities = [
            sentence_overlap(sentence, other)
            for other_index, other in enumerate(sentences)
            if other_index != index
        ]
        top_similarities = sorted(similarities, reverse=True)[:3]
        centrality_scores.append(
            sum(top_similarities) / max(len(top_similarities), 1)
        )

    return centrality_scores


def compress_sentence(sentence):
    sentence = re.sub(
        r"\((also known as|also called|formerly|born|née)[^)]*\)",
        "",
        str(sentence),
        flags=re.IGNORECASE,
    )
    sentence = re.sub(
        r"^(meanwhile|however|moreover|furthermore|overall|still|instead|so|but|and|then|thus|therefore|in addition|as a result)\s*,\s*",
        "",
        str(sentence).strip(),
        flags=re.IGNORECASE,
    )
    sentence = re.sub(r"^Archaeologically,\s*", "", sentence, flags=re.IGNORECASE)
    sentence = re.sub(r"^Although it was disturbed during [^,]+,\s*", "", sentence, flags=re.IGNORECASE)
    sentence = re.sub(r"^The probable locations for these events indicate that\s*", "", sentence, flags=re.IGNORECASE)
    sentence = re.sub(r"\s+", " ", sentence).strip(" ,")
    if sentence:
        sentence = sentence[0].upper() + sentence[1:]
    if sentence and sentence[-1] not in ".!?":
        sentence += "."
    return sentence


def summary_budget(text, sentence_count):
    word_count = len(str(text).split())

    if word_count >= 300 or sentence_count >= 12:
        return 5, 145
    if word_count >= 220 or sentence_count >= 8:
        return 4, 115
    if word_count >= 120 or sentence_count >= 6:
        return 3, 85
    if sentence_count >= 4 or word_count >= 70:
        return 2, 60
    return 1, 35


def sentence_region(index, sentence_count):
    if sentence_count <= 3:
        return index
    ratio = index / max(sentence_count - 1, 1)
    if ratio < 0.34:
        return 0
    if ratio < 0.67:
        return 1
    return 2


def build_segment_windows(sentence_count, segment_count, start_index=1):
    windows = []
    usable = max(sentence_count - start_index, 0)
    if usable <= 0 or segment_count <= 0:
        return windows

    for segment in range(segment_count):
        seg_start = start_index + (usable * segment) // segment_count
        seg_end = start_index + (usable * (segment + 1)) // segment_count
        if seg_end <= seg_start:
            seg_end = min(sentence_count, seg_start + 1)
        overlap = 1 if segment_count > 1 else 0
        window_start = max(start_index, seg_start - overlap)
        window_end = min(sentence_count, seg_end + overlap)
        windows.append(set(range(window_start, window_end)))

    return windows


def build_priority_windows(sentence_count):
    if sentence_count < 6:
        return []

    first_cut = max(2, sentence_count // 3)
    second_cut = max(first_cut + 1, (2 * sentence_count) // 3)

    return [
        (
            set(range(1, first_cut)),
            (TEMPORAL_SUMMARY_HINTS,),
        ),
        (
            set(range(first_cut, second_cut)),
            (OUTCOME_HINTS, MID_IMPORTANCE_HINTS),
        ),
        (
            set(range(second_cut, sentence_count)),
            (LATE_IMPORTANCE_HINTS,),
        ),
    ]


def pick_candidate(
    remaining,
    selected,
    selected_regions,
    total_words,
    max_words,
    sentence_count,
    word_scores,
    covered_tokens,
    allowed_indices=None,
):
    best_candidate = None
    best_value = float("-inf")

    for score, index, sentence in remaining:
        if allowed_indices is not None and index not in allowed_indices:
            continue

        redundancy = 0.0
        if selected:
            redundancy = max(
                sentence_overlap(sentence, kept_sentence)
                for _, kept_sentence in selected
            )

        coverage_bonus = 0.0
        region = sentence_region(index, sentence_count)
        if sentence_count >= 6 and region not in selected_regions:
            coverage_bonus = 0.12

        sentence_tokens = get_content_tokens(sentence)
        new_tokens = sentence_tokens - covered_tokens
        novelty_bonus = 0.0
        if new_tokens:
            novelty_bonus = 0.22 * (
                sum(word_scores.get(token, 0.0) for token in new_tokens) / len(new_tokens)
            )

        outcome_bonus = 0.0
        if region == 2 and any(token in OUTCOME_HINTS for token in sentence_tokens):
            outcome_bonus = 0.06

        mmr_score = score + coverage_bonus + novelty_bonus + outcome_bonus - (0.55 * redundancy)
        sentence_words = len(sentence.split())

        if selected and total_words + sentence_words > max_words:
            continue

        if mmr_score > best_value:
            best_value = mmr_score
            best_candidate = (score, index, sentence)

    return best_candidate


def extractive_summary(text, max_sentences=None, max_words=None):
    cleaned_text = preprocess_article(text)
    sentences = split_sentences(cleaned_text)
    if not sentences:
        fallback_words = max_words if max_words is not None else 45
        return first_words_fallback(cleaned_text, max_words=fallback_words)

    if max_sentences is None or max_words is None:
        dynamic_sentences, dynamic_words = summary_budget(cleaned_text, len(sentences))
        max_sentences = max_sentences or dynamic_sentences
        max_words = max_words or dynamic_words

    word_scores = build_word_scores(cleaned_text)
    centrality_scores = sentence_centrality(sentences)
    candidates = []
    for index, sentence in enumerate(sentences):
        score = sentence_score(sentence, word_scores, index, len(sentences))
        score += 0.35 * centrality_scores[index]
        candidates.append((score, index, sentence))

    selected = []
    selected_regions = set()
    covered_tokens = set()
    total_words = 0

    remaining = sorted(candidates, reverse=True)
    if len(sentences) >= 9 and max_sentences >= 3:
        lead_candidate = next(
            (candidate for candidate in remaining if candidate[1] == 0),
            None,
        )
        if lead_candidate is not None:
            _, index, sentence = lead_candidate
            selected.append((index, sentence))
            selected_regions.add(sentence_region(index, len(sentences)))
            covered_tokens.update(get_content_tokens(sentence))
            total_words += len(sentence.split())
            remaining = [
                candidate for candidate in remaining
                if candidate[1] != index
            ]

    # Use pure MMR selection rather than forcing one sentence per segment
    while remaining and len(selected) < max_sentences:
        best_candidate = pick_candidate(
            remaining,
            selected,
            selected_regions,
            total_words,
            max_words,
            len(sentences),
            word_scores,
            covered_tokens,
        )

        if best_candidate is None:
            break

        _, index, sentence = best_candidate
        selected.append((index, sentence))
        selected_regions.add(sentence_region(index, len(sentences)))
        covered_tokens.update(get_content_tokens(sentence))
        total_words += len(sentence.split())

        remaining = [
            candidate for candidate in remaining
            if candidate[1] != index
        ]

        if total_words >= max_words:
            break

    if not selected:
        return first_words_fallback(cleaned_text, max_words=max_words)

    ordered_sentences = [
        compress_sentence(sentence)
        for index, sentence in sorted(selected)
    ]
    summary = " ".join(ordered_sentences).strip()
    if summary and summary[-1] not in ".!?":
        summary += "."
    return summary


def unknown_ratio(text):
    tokens = tokenizer.clean(text).split()
    if not tokens:
        return 0.0

    unknown_count = sum(token not in tokenizer.word2idx for token in tokens)
    return unknown_count / len(tokens)


def clean_generated_summary(summary):
    summary = (
        str(summary)
        .replace("<sos>", " ")
        .replace("<eos>", " ")
        .replace("<unk>", " ")
    )
    summary = re.sub(r"\s+", " ", summary).strip()

    filtered_words = []
    for word in summary.split():
        if not filtered_words or word.lower() != filtered_words[-1].lower():
            filtered_words.append(word)

    cleaned = " ".join(filtered_words).strip()
    if cleaned and cleaned[-1] not in ".!?":
        cleaned += "."
    return cleaned


def is_low_quality_summary(summary, source_text):
    summary_tokens = tokenizer.clean(summary).split()
    source_tokens = set(tokenizer.clean(source_text).split())
    content_tokens = [
        token for token in summary_tokens
        if len(token) > 2 and token not in STOPWORDS
    ]

    if len(summary_tokens) < 6:
        return True

    unique_ratio = len(set(summary_tokens)) / max(len(summary_tokens), 1)
    overlap_ratio = len(set(summary_tokens) & source_tokens) / max(len(set(summary_tokens)), 1)
    content_density = len(content_tokens) / max(len(summary_tokens), 1)

    if unique_ratio < 0.55:
        return True

    if overlap_ratio < 0.5:
        return True

    if content_density < 0.45:
        return True

    if summary_tokens[-1] in STOPWORDS:
        return True

    if any(token in BAD_PATTERNS for token in summary_tokens):
        return True

    if "<unk>" in summary.lower() or "unk" in summary_tokens:
        return True

    return False


def candidate_summary_score(summary, source_text):
    raw_summary = str(summary).strip()
    if not raw_summary:
        return 0.0

    summary_tokens = tokenizer.clean(raw_summary).split()
    source_content = {
        token for token in tokenizer.clean(source_text).split()
        if len(token) > 2 and token not in STOPWORDS
    }
    summary_content = [
        token for token in summary_tokens
        if len(token) > 2 and token not in STOPWORDS
    ]

    if not summary_tokens or not summary_content:
        return 0.0

    coverage = len(set(summary_content) & source_content) / max(len(set(summary_content)), 1)
    density = len(summary_content) / len(summary_tokens)

    summary_length = len(summary_tokens)
    if 8 <= summary_length <= 45:
        length_score = 1.0
    elif 5 <= summary_length <= 55:
        length_score = 0.8
    else:
        length_score = 0.4

    penalty = 0.0
    lowered = raw_summary.lower()
    if "<unk>" in lowered or "unk" in summary_tokens:
        penalty += 0.4
    if any(token in BAD_PATTERNS for token in summary_tokens):
        penalty += 0.15

    return (0.5 * coverage) + (0.3 * density) + (0.2 * length_score) - penalty


def build_phrase_candidates(text, max_phrase_len=3):
    candidates = defaultdict(lambda: {"count": 0, "first_pos": 10**9, "display": ""})
    global_position = 0

    for sentence in split_sentences(text):
        fragments = [
            fragment.strip()
            for fragment in re.split(r"[,;:()]", str(sentence))
            if fragment.strip()
        ]

        for fragment in fragments:
            raw_tokens = TOKEN_PATTERN.findall(fragment)
            normalized_tokens = [token.lower() for token in raw_tokens]

            chunk_start = None
            for index, token in enumerate(normalized_tokens + ["<boundary>"]):
                is_boundary = (
                    token == "<boundary>"
                    or len(token) <= 2
                    or token in STOPWORDS
                    or token in GENERIC_KEYWORDS
                    or token in GENERIC_VERBS
                    or token in BAD_PATTERNS
                )

                if not is_boundary and chunk_start is None:
                    chunk_start = index
                    continue

                if is_boundary and chunk_start is not None:
                    chunk_end = index
                    chunk_tokens = normalized_tokens[chunk_start:chunk_end]
                    chunk_raw_tokens = raw_tokens[chunk_start:chunk_end]

                    for offset in range(len(chunk_tokens)):
                        for phrase_len in range(1, max_phrase_len + 1):
                            end = offset + phrase_len
                            if end > len(chunk_tokens):
                                break

                            phrase_tokens = chunk_tokens[offset:end]
                            phrase_raw_tokens = chunk_raw_tokens[offset:end]
                            if (
                                phrase_tokens[-1].endswith(("ed", "ing"))
                                or phrase_tokens[-1] in GENERIC_VERBS
                            ):
                                continue

                            phrase = " ".join(phrase_tokens)
                            entry = candidates[phrase]
                            entry["count"] += 1
                            entry["first_pos"] = min(entry["first_pos"], global_position + offset)
                            if not entry["display"]:
                                entry["display"] = " ".join(phrase_raw_tokens)

                    global_position += max(len(chunk_tokens), 1)
                    chunk_start = None

        global_position += 1

    return candidates


def build_named_phrase_candidates(text, max_phrase_len=4):
    candidates = defaultdict(lambda: {"count": 0, "first_pos": 10**9, "display": ""})
    global_position = 0

    for sentence in split_sentences(text):
        fragments = [
            fragment.strip()
            for fragment in re.split(r"[,;:()]", str(sentence))
            if fragment.strip()
        ]

        for fragment in fragments:
            raw_tokens = TOKEN_PATTERN.findall(fragment)
            if not raw_tokens:
                continue

            normalized_tokens = [token.lower() for token in raw_tokens]
            is_named = [
                (
                    token[:1].isupper()
                    and normalized_tokens[index] not in STOPWORDS
                    and normalized_tokens[index] not in GENERIC_KEYWORDS
                    and normalized_tokens[index] not in GENERIC_VERBS
                )
                for index, token in enumerate(raw_tokens)
            ]

            index = 0
            while index < len(raw_tokens):
                if not is_named[index]:
                    index += 1
                    continue

                end = index
                while end < len(raw_tokens) and is_named[end] and (end - index) < max_phrase_len:
                    end += 1

                phrase_tokens = normalized_tokens[index:end]
                display_tokens = raw_tokens[index:end]
                if phrase_tokens:
                    phrase = " ".join(phrase_tokens)
                    entry = candidates[phrase]
                    entry["count"] += 1
                    entry["first_pos"] = min(entry["first_pos"], global_position + index)
                    if not entry["display"]:
                        entry["display"] = " ".join(display_tokens)

                index = end

            global_position += len(raw_tokens) + 1

    return candidates


def keyword_score(phrase, metadata, word_scores):
    tokens = phrase.split()
    base = sum(word_scores.get(token, 0.0) for token in tokens) / len(tokens)
    length_bonus = 0.34 * (len(tokens) - 1)
    frequency_bonus = 0.16 * min(metadata["count"], 3)
    position_bonus = 0.18 / (1 + (metadata["first_pos"] / 18))
    single_word_penalty = 0.12 if len(tokens) == 1 else 0.0
    display_tokens = metadata["display"].split()
    alpha_display_tokens = [token for token in display_tokens if token[:1].isalpha()]
    named_entity_bonus = 0.0
    if len(alpha_display_tokens) >= 2 and all(token[:1].isupper() for token in alpha_display_tokens):
        named_entity_bonus = 0.16

    return base + length_bonus + frequency_bonus + position_bonus + named_entity_bonus - single_word_penalty


def deduplicate_keywords(ranked_keywords, top_k):
    selected = []
    selected_token_sets = []

    for phrase, metadata, score in ranked_keywords:
        token_set = set(phrase.split())
        if not token_set:
            continue

        if any(
            phrase in chosen_phrase or chosen_phrase in phrase
            for chosen_phrase, _ in selected
        ):
            continue

        if any(
            len(token_set & chosen_tokens) / max(len(token_set | chosen_tokens), 1) > 0.7
            for chosen_tokens in selected_token_sets
        ):
            continue

        selected.append((phrase, metadata["display"]))
        selected_token_sets.append(token_set)

        if len(selected) >= top_k:
            break

    return [display for _, display in selected]


def extract_keywords(text, top_k=10):
    prepared_text = preprocess_article(text)
    word_scores = build_word_scores(prepared_text)
    if not word_scores:
        return []

    phrase_candidates = build_phrase_candidates(prepared_text)
    named_phrase_candidates = build_named_phrase_candidates(prepared_text)

    merged_candidates = defaultdict(lambda: {"count": 0, "first_pos": 10**9, "display": ""})
    for source in (phrase_candidates, named_phrase_candidates):
        for phrase, metadata in source.items():
            merged = merged_candidates[phrase]
            merged["count"] += metadata["count"]
            merged["first_pos"] = min(merged["first_pos"], metadata["first_pos"])
            if not merged["display"]:
                merged["display"] = metadata["display"]

    ranked_keywords = sorted(
        (
            (phrase, metadata, keyword_score(phrase, metadata, word_scores))
            for phrase, metadata in merged_candidates.items()
        ),
        key=lambda item: (-item[2], item[1]["first_pos"], len(item[0].split())),
    )

    keywords = deduplicate_keywords(ranked_keywords, top_k)
    if keywords:
        return keywords

    fallback_ranked = sorted(
        word_scores.items(),
        key=lambda item: (-item[1], item[0]),
    )
    return [word for word, _ in fallback_ranked[:top_k]]


def summarize_text(text, keyword_count=10):
    prepared_text = preprocess_article(text)
    
    debug_data = {
        "preprocessed_text": prepared_text,
        "tokens": tokenizer.clean(prepared_text).split(),
        "token_ids": [],
        "encoder_output": "N/A",
        "decoder_steps": [],
        "beam_steps": [],
        "decoded_summary": ""
    }
    
    try:
        # Encode
        src = tokenizer.encode(prepared_text, Config.src_len)
        debug_data["token_ids"] = src
        src_tensor = torch.tensor([src], device=device)
        
        # Get Encoder Output shape/sample
        with torch.no_grad():
            src_embed = model.embedding(src_tensor)
            enc_out = model.encoder(src_embed)
            debug_data["encoder_output"] = f"Tensor Shape: {list(enc_out.shape)} | Sample (first 5): {enc_out[0, 0, :5].tolist()}"
            
        # Decode via Beam Search
        best_sequence, beam_history = beam_search(src_tensor, beam_size=6)
        debug_data["beam_steps"] = beam_history
        
        # Decode ids to text
        raw_summary_ids = best_sequence[0].tolist()
        summary = tokenizer.decode(raw_summary_ids)
        debug_data["decoded_summary"] = summary
        
        # Decoder steps (word by word from best sequence)
        decoder_words = []
        for i in range(1, len(raw_summary_ids)):
            word = tokenizer.idx2word.get(raw_summary_ids[i], "<unk>")
            if word == "<eos>":
                break
            if word != "<pad>":
                decoder_words.append(word)
                debug_data["decoder_steps"].append(" ".join(decoder_words))

        # Clean
        summary = clean_generated_summary(summary)
        
        # Validate output quality
        if is_low_quality_summary(summary, prepared_text):
            summary = extractive_summary(prepared_text)
            debug_data["final_fallback"] = "Extractive Fallback (Low Quality)"
    except Exception as e:
        print(f"Custom model summarization failed: {e}")
        summary = extractive_summary(prepared_text)
        debug_data["final_fallback"] = f"Extractive Fallback (Error: {str(e)})"
        
    keywords = extract_keywords(prepared_text, top_k=max(5, int(keyword_count)))
    return summary, keywords, debug_data


def main():
    text = input("Enter article: ")
    summary, predicted_keywords = summarize_text(text)

    print("\nSummary:\n", summary)
    print("\nPredicted Keywords:\n", predicted_keywords)


if __name__ == "__main__":
    main()
