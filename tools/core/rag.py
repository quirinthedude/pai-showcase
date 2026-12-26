import re
import sqlite3
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

STOPWORDS = {
    # English
    "the", "a", "an", "and", "or", "of", "in", "on", "to", "for", "with",
    "is", "are", "was", "were", "be", "being", "been", "what", "who", "where",
    "when", "why", "how",
    # German
    "und", "oder", "ein", "eine", "einer", "einem", "einen", "der", "die", "das",
    "des", "dem", "den", "ist", "sind", "war", "waren", "wird", "werden", "wie",
    "als", "was", "wer", "wo", "warum", "weshalb", "wieso", "dass", "das", "von",
    "vom", "zu", "zum", "zur", "auf", "aus", "bei", "mit", "nach", "seit", "durch",
    "für", "gegen", "ohne", "um", "in", "im", "an", "am", "es", "er", "sie", "ihr",
    "wir", "ihnen", "mir", "mich", "dir", "dich", "sich", "mein", "dein", "sein",
    "nicht", "ja", "nein", "doch", "auch", "so", "nur", "noch", "schon", "aber", "hier",
    "dort", "dann", "wann", "weil", "wenn", "ob", "also", "diese", "dieser", "dieses",
    "jenes", "jener", "jede", "jeder", "jedes"
}

@dataclass
class QueryPlan:
    raw_query: str
    phrases: List[str] = field(default_factory=list)
    terms: List[str] = field(default_factory=list)
    tokens: List[str] = field(default_factory=list)

def extract_phrases(query: str) -> List[str]:
    phrases = []
    search_text = query

    # 1. Extract quoted phrases
    for match in re.finditer(r'"([^"]+)"', search_text):
        phrase = match.group(1).strip()
        if phrase:
            phrases.append(phrase.lower())
    search_text = re.sub(r'"[^"]+"', ' ', search_text)

    # 2. Extract Word + Number patterns (Preserving German Umlauts & ß)
    for match in re.finditer(r'\b([a-zA-ZäöüÄÖÜß]+)\s+(\d+)\b', search_text):
        phrases.append(f"{match.group(1).lower()} {match.group(2)}")

    return phrases

def build_query_plan(raw_query: str) -> QueryPlan:
    phrases = extract_phrases(raw_query)
    
    cleaned_text = re.sub(r'[^\w\s]', ' ', raw_query)
    cleaned_text = cleaned_text.replace('_', ' ')
    
    raw_tokens = cleaned_text.split()
    
    tokens = []
    terms = []
    seen = set()

    for token in raw_tokens:
        clean_token = token.lower()
        if not clean_token:
            continue
            
        tokens.append(clean_token)
        
        if clean_token in STOPWORDS:
            continue
        # Remove short tokens EXCEPT numbers
        if len(clean_token) <= 1 and not clean_token.isdigit():
            continue
            
        if clean_token not in seen:
            seen.add(clean_token)
            terms.append(clean_token)

    return QueryPlan(raw_query=raw_query, phrases=phrases, terms=terms, tokens=tokens)

def build_fts_query(plan: QueryPlan) -> str:
    phrase_fts = " AND ".join(f'"{p}"' for p in plan.phrases)
    term_fts = " AND ".join(plan.terms)

    if phrase_fts and term_fts:
        return f'{phrase_fts} OR ({term_fts})'
    elif phrase_fts:
        return phrase_fts
    elif term_fts:
        return term_fts
    
    return ""

def sanitize_fts_query(user_q: str) -> str:
    plan = build_query_plan(user_q)
    return build_fts_query(plan)

def retrieve(
    con: sqlite3.Connection,
    query: str,
    k: int,
) -> Tuple[str, List[Dict[str, Any]]]:
    # 1. Generate the structured plan and the exact string to query FTS
    plan = build_query_plan(query)
    fts_q = build_fts_query(plan)
    
    if not fts_q:
        return fts_q, []

    # 2. Fetch a deeper pool from SQLite to give the reranker swap-room
    fetch_limit = k * 3
    rows = con.execute(
        """
        SELECT
            c.title, c.source, c.path, c.text,
            bm25(chunks_fts) AS score
        FROM chunks_fts
        JOIN chunks c ON c.id = chunks_fts.rowid
        WHERE chunks_fts MATCH ?
        ORDER BY score
        LIMIT ?
        """,
        (fts_q, fetch_limit)
    ).fetchall()

    results: List[Dict[str, Any]] = []
    for i, r in enumerate(rows):
        text = r[3] or ""
        text_lower = text.lower()

        term_overlap_count = sum(
            1
            for t in plan.terms
            if re.search(r"\b" + re.escape(t) + r"\b", text_lower)
        )
        contains_exact_phrase = False
        if plan.phrases:
            contains_exact_phrase = any(p in text_lower for p in plan.phrases)

        # SQLite FTS5 bm25 is negative; invert it to positive (higher is better)
        base_score = abs(r[4] or 0.0)
        
        # 3. Apply Heuristic Adjustments
        # Phrase Boost (+30% multiplier)
        score = base_score * 1.3 if contains_exact_phrase else base_score
        
        # Term Overlap Boost (+0.05 flat addition per matched term)
        score += (term_overlap_count * 0.05)
        
        # Light Length Penalty (-0.0001 per char)
        score -= (len(text) * 0.0001)

        results.append({
            "doc_title": r[0],
            "source": r[1],
            "pdf_path": r[2],
            "text": text,
            "score": score,
            "fts_rank": i + 1,
            "fts_base_score": base_score,
            "contains_exact_phrase": contains_exact_phrase
        })
        
    # 4. Semantic Grouping: Exact phrase matches ALWAYS rank above partial matches.
    results.sort(key=lambda x: (x["contains_exact_phrase"], x["score"]), reverse=True)
    
    # Return sliced to the requested original `k` limit
    return fts_q, results[:k]

def _normalize_match_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower())


def _phrase_in_text(phrase: str, normalized_text: str) -> bool:
    normalized_phrase = _normalize_match_text(phrase).strip()
    if not normalized_phrase:
        return False
    pattern = r"(?<!\w)" + re.escape(normalized_phrase) + r"(?!\w)"
    return re.search(pattern, normalized_text) is not None


def _term_in_text(term: str, normalized_text: str) -> bool:
    return re.search(r"\b" + re.escape(term) + r"\b", normalized_text) is not None


def _phrase_words(phrase: str) -> List[str]:
    return re.findall(r"[^\W_]+", phrase.lower())


def evaluate_evidence(
    query: str,
    contexts: List[Dict[str, Any]],
    min_hits: int = 1,
) -> Dict[str, Any]:
    plan = build_query_plan(query)
    required_phrases = list(plan.phrases)
    phrase_words = {
        word for phrase in required_phrases for word in _phrase_words(phrase)
    }
    additional_terms = [term for term in plan.terms if term not in phrase_words]
    required_overlap = max(1, len(plan.terms) - 1)

    passages: List[Dict[str, Any]] = []
    term_overlap_max = 0
    any_coverage_complete = False

    for context in contexts:
        normalized_text = _normalize_match_text(context.get("text", ""))
        phrases_found = [
            phrase for phrase in required_phrases
            if _phrase_in_text(phrase, normalized_text)
        ]
        phrases_missing = [
            phrase for phrase in required_phrases
            if phrase not in phrases_found
        ]
        terms_found = [
            term for term in additional_terms
            if _term_in_text(term, normalized_text)
        ]
        terms_missing = [
            term for term in additional_terms
            if term not in terms_found
        ]
        term_overlap = sum(
            1 for term in plan.terms
            if _term_in_text(term, normalized_text)
        )
        term_overlap_max = max(term_overlap_max, term_overlap)

        if required_phrases:
            coverage_complete = not phrases_missing and not terms_missing
        elif len(plan.terms) > 1:
            coverage_complete = term_overlap >= required_overlap
        else:
            coverage_complete = term_overlap >= 1

        if coverage_complete:
            any_coverage_complete = True

        passages.append(
            {
                "doc_title": context.get("doc_title", ""),
                "source": (
                    context.get("pdf_path")
                    or context.get("source")
                    or ""
                ),
                "phrases_found": phrases_found,
                "phrases_missing": phrases_missing,
                "terms_found": terms_found,
                "terms_missing": terms_missing,
                "term_overlap": term_overlap,
                "coverage_complete": coverage_complete,
            }
        )

    if not contexts:
        status = "INSUFFICIENT_CONTEXT"
        decision_reason = "no passages were retrieved"
    elif term_overlap_max == 0:
        status = "INSUFFICIENT_CONTEXT"
        decision_reason = "no query term or phrase overlaps the retrieved text"
    elif len(plan.terms) <= 1:
        status = "WEAKLY_GROUNDED"
        decision_reason = (
            "single-term policy: one filtered term is not enough for GROUNDED, "
            "even when passage coverage is complete"
        )
    elif len(contexts) < min_hits:
        status = "WEAKLY_GROUNDED"
        decision_reason = (
            f"min_hits not met: {len(contexts)} passage(s) retrieved, "
            f"{min_hits} required"
        )
    elif any_coverage_complete:
        status = "GROUNDED"
        decision_reason = (
            "at least one passage covers all required phrases and additional terms"
        )
    else:
        status = "WEAKLY_GROUNDED"
        decision_reason = (
            "useful partial hits found, but no single passage covers the full query"
        )

    return {
        "status": status,
        "decision_reason": decision_reason,
        "required_phrases": required_phrases,
        "additional_terms": additional_terms,
        "passages": passages,
    }


def assess_evidence(query: str, contexts: List[Dict[str, Any]], min_hits: int = 1) -> str:
    return evaluate_evidence(query, contexts, min_hits=min_hits)["status"]
