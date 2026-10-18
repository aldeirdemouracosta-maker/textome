"""
Anonimização de corpus (LGPD / comitê de ética).

Três camadas, da mais confiável à mais automática:
1. Lista do pesquisador (nomes de participantes, lugares, instituições) —
   cada entrada vira um marcador estável: "Maria da Silva" → PESSOA_1 em todo o corpus.
2. Padrões: e-mail, telefone, CPF, CNPJ, CEP, URL.
3. Opcional: reconhecimento de entidades com spaCy (pt_core_news_*), se instalado.

Além disso, lista "candidatos a revisar": palavras com inicial maiúscula no meio
da frase que não foram substituídas — possíveis nomes que escaparam.

A tabela de correspondência (marcador → original) é gravada à parte e NÃO deve
ser compartilhada com o corpus.
"""

from __future__ import annotations

import csv
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from corpus import Document

CATEGORIES = {"PESSOA", "LOCAL", "INSTITUICAO", "OUTRO"}

PATTERNS: List[Tuple[str, re.Pattern]] = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")),
    ("URL", re.compile(r"\b(?:https?://|www\.)\S+", re.IGNORECASE)),
    ("CNPJ", re.compile(r"\b\d{2}\.?\d{3}\.?\d{3}/?\d{4}-?\d{2}\b")),
    ("CPF", re.compile(r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b|\b\d{11}\b")),
    # Exige DDD (com ou sem parênteses) ou celular com 9 inicial e hífen: evita "2010-2020".
    ("TELEFONE", re.compile(r"(?:\+55\s?)?(?:\(\d{2}\)\s?|\b\d{2}\s)9?\d{4}-?\d{4}\b|\b9\d{4}-\d{4}\b")),
    ("CEP", re.compile(r"\b\d{5}-\d{3}\b")),
]

SPACY_LABELS = {"PER": "PESSOA", "PERSON": "PESSOA", "LOC": "LOCAL", "GPE": "LOCAL",
                "ORG": "INSTITUICAO"}

# Palavras que costumam vir com maiúscula no meio da frase sem serem nomes próprios
# de pessoas (para não poluir a lista de candidatos).
COMMON_CAPITALIZED = {
    "deus", "brasil", "sus", "eu", "ele", "ela", "não", "sim", "senhor", "senhora", "dona",
    "seu", "doutor", "doutora", "governo", "estado", "prefeitura", "escola", "hospital",
    "janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto", "setembro",
    "outubro", "novembro", "dezembro", "segunda", "terça", "quarta", "quinta", "sexta",
    "sábado", "domingo", "natal", "páscoa",
}

_PLACEHOLDER = re.compile(r"\b(?:PESSOA|LOCAL|INSTITUICAO|OUTRO|EMAIL|URL|CNPJ|CPF|TELEFONE|CEP)_\d+\b")


def _fold(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn").lower()


@dataclass
class Entry:
    category: str
    original: str                      # forma principal (vai para a tabela)
    aliases: Tuple[str, ...] = ()      # variantes que recebem o MESMO marcador


def load_entries(path: str | Path) -> List[Entry]:
    """
    Um item por linha: "Maria da Silva" (vira PESSOA) ou "LOCAL;Vila Esperança".
    Variantes da mesma pessoa/lugar separadas por "|" recebem o mesmo marcador:
    "Maria da Silva|Maria|Dona Maria". Linhas vazias e iniciadas por # são ignoradas.
    """
    entries = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ";" in line:
            cat, name = (p.strip() for p in line.split(";", 1))
            cat = _fold(cat).upper()
            cat = cat if cat in CATEGORIES else "OUTRO"
        else:
            cat, name = "PESSOA", line
        names = [n.strip() for n in name.split("|") if n.strip()]
        if names:
            entries.append(Entry(cat, names[0], tuple(names[1:])))
    return entries


@dataclass
class AnonymizationReport:
    replacements: Counter = field(default_factory=Counter)      # por categoria
    mapping: Dict[str, str] = field(default_factory=dict)       # marcador → original
    candidates: Counter = field(default_factory=Counter)        # possíveis nomes restantes
    header_warnings: List[str] = field(default_factory=list)

    def summary_lines(self) -> List[str]:
        lines = [f"{cat}: {n} substituição(ões)" for cat, n in sorted(self.replacements.items())]
        if self.candidates:
            top = ", ".join(f"{w} ({n})" for w, n in self.candidates.most_common(15))
            lines.append(f"Revise possíveis nomes não substituídos: {top}")
        lines += self.header_warnings
        return lines or ["nenhuma substituição"]


class Anonymizer:
    def __init__(self, entries: Sequence[Entry] = (), use_patterns: bool = True,
                 spacy_model: Optional[str] = None):
        self.use_patterns = use_patterns
        self.report = AnonymizationReport()
        self._keys: Dict[Tuple[str, str], str] = {}   # (categoria, original normalizado) → marcador
        self._counters: Counter = Counter()
        self._entries = list(entries)
        # Todas as variantes, das mais longas para as mais curtas ("Maria da Silva" antes de "Maria").
        variants = [(e, v) for e in self._entries for v in (e.original, *e.aliases)]
        variants.sort(key=lambda ev: -len(ev[1]))
        self._entry_patterns = [
            (e, re.compile(r"(?<!\w)" + r"\s+".join(re.escape(w) for w in v.split()) + r"(?!\w)",
                           re.IGNORECASE))
            for e, v in variants
        ]
        self._nlp = None
        if spacy_model:
            import spacy  # ImportError tratado por quem chama

            self._nlp = spacy.load(spacy_model)

    def placeholder(self, category: str, original: str) -> str:
        key = (category, _fold(" ".join(original.split())))
        if key not in self._keys:
            self._counters[category] += 1
            tag = f"{category}_{self._counters[category]}"
            self._keys[key] = tag
            self.report.mapping[tag] = original
        self.report.replacements[category] += 1
        return self._keys[key]

    def anonymize_text(self, text: str) -> str:
        for entry, pattern in self._entry_patterns:
            text = pattern.sub(lambda m, e=entry: self.placeholder(e.category, e.original), text)
        if self.use_patterns:
            for category, pattern in PATTERNS:
                text = pattern.sub(lambda m, c=category: self.placeholder(c, m.group(0)), text)
        if self._nlp is not None:
            doc = self._nlp(text)
            for ent in sorted(doc.ents, key=lambda e: -e.start_char):
                cat = SPACY_LABELS.get(ent.label_)
                if cat and not _PLACEHOLDER.search(ent.text):
                    text = text[:ent.start_char] + self.placeholder(cat, ent.text) + text[ent.end_char:]
        self._collect_candidates(text)
        return text

    def _collect_candidates(self, text: str) -> None:
        for sentence in re.split(r"(?<=[.!?…])\s+|\n+", text):
            words = re.findall(r"[^\W\d_][\w'-]*", sentence)
            for w in words[1:]:  # ignora a primeira palavra da frase
                if w[0].isupper() and not _PLACEHOLDER.match(w) and not w.isupper() \
                        and _fold(w) not in COMMON_CAPITALIZED and len(w) > 2:
                    self.report.candidates[w] += 1

    def anonymize_documents(self, docs: Iterable[Document]) -> List[Document]:
        out = []
        names = [_fold(v.split()[0]) for e in self._entries if e.category == "PESSOA"
                 for v in (e.original, *e.aliases)]
        for i, d in enumerate(docs, 1):
            header = d.header
            for tok in header.split()[1:]:
                value = _fold(tok.partition("_")[2])
                if value and any(n and n == value for n in names):
                    self.report.header_warnings.append(
                        f"documento {i}: a variável '{tok}' parece conter um nome — renomeie no cabeçalho")
            out.append(Document(self.anonymize_text(d.text), header))
        return out


def write_mapping(report: AnonymizationReport, path: str | Path) -> Path:
    path = Path(path)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(["marcador", "original"])
        for tag, original in report.mapping.items():
            w.writerow([tag, original])
    return path


def deanonymize(text: str, mapping: Dict[str, str]) -> str:
    """Reverte os marcadores (uso interno do pesquisador, nunca no material publicado)."""
    return _PLACEHOLDER.sub(lambda m: mapping.get(m.group(0), m.group(0)), text)
