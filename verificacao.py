"""
Diagnóstico do ambiente: confere, em segundos, se cada parte do Textome está
pronta e diz exatamente o que falta instalar.

  python cli.py verificar [--modelo qwen2.5:7b]
"""

from __future__ import annotations

import importlib
import platform
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

OK, AVISO, FALTA = "ok", "aviso", "falta"
ICON = {OK: "✔", AVISO: "!", FALTA: "✘"}


@dataclass
class Check:
    area: str
    item: str
    status: str
    detail: str = ""
    fix: str = ""
    essential: bool = False


def _module(name: str) -> Optional[str]:
    """Versão do módulo, ou None se não importar."""
    try:
        mod = importlib.import_module(name)
    except Exception:
        return None
    return str(getattr(mod, "__version__", "instalado"))


def check_python() -> List[Check]:
    v = sys.version_info
    status = OK if v >= (3, 10) else FALTA
    checks = [Check("Python", "versão", status, platform.python_version(),
                    "instale Python 3.10 ou mais novo", essential=True)]
    for mod, pkg in [("streamlit", "streamlit"), ("yaml", "pyyaml"), ("numpy", "numpy"),
                     ("scipy", "scipy"), ("matplotlib", "matplotlib"), ("networkx", "networkx"),
                     ("wordcloud", "wordcloud"), ("docx", "python-docx"), ("openpyxl", "openpyxl"),
                     ("ollama", "ollama")]:
        ver = _module(mod)
        checks.append(Check("Python", pkg, OK if ver else FALTA, ver or "",
                            "pip install -r requirements.txt", essential=True))
    return checks


def check_r() -> List[Check]:
    checks: List[Check] = []
    r_bin = shutil.which("R") or shutil.which("Rscript")
    checks.append(Check("R", "R instalado", OK if r_bin else FALTA, r_bin or "",
                        "Ubuntu: sudo apt install r-base r-base-dev · Windows/macOS: use o Docker",
                        essential=True))
    ver = _module("rpy2")
    checks.append(Check("R", "rpy2", OK if ver else FALTA, ver or "",
                        "pip install -r requirements-r.txt", essential=True))
    if not (r_bin and ver):
        return checks
    try:
        import rpy2.robjects as ro

        r_version = str(ro.r("paste(R.version$major, R.version$minor, sep='.')")[0])
        checks.append(Check("R", "versão do R", OK, r_version))
        for pkg in ("quanteda", "rainette"):
            # isTRUE(): requireNamespace devolve valor invisível (None em algumas versões do rpy2)
            present = bool(ro.r(f'isTRUE(requireNamespace("{pkg}", quietly = TRUE))')[0])
            checks.append(Check("R", pkg, OK if present else FALTA, "",
                                f'no R: install.packages("{pkg}")', essential=True))
    except Exception as e:
        msg = str(e).splitlines()[0][:160]
        fix = "teste no Python: import rpy2.robjects (a mensagem acima indica a causa)"
        if "R_getVar" in msg:
            fix = "rpy2 recente exige R >= 4.5: atualize o R ou use pip install 'rpy2<3.6'"
        elif "libR.so" in msg:
            fix = "defina LD_LIBRARY_PATH com a pasta lib do R (ex.: /usr/lib/R/lib)"
        checks.append(Check("R", "rpy2 conecta ao R", FALTA, msg, fix, essential=True))
    return checks


def check_ollama(model: str, host: Optional[str] = None,
                 lister: Optional[Callable[[], List[str]]] = None) -> List[Check]:
    from llm_interpreter import DEFAULT_HOST, list_available_models

    host = host or DEFAULT_HOST
    models = lister() if lister else list_available_models(host)
    if not models:
        return [Check("IA local", f"Ollama em {host}", FALTA, "sem resposta",
                      "instale em https://ollama.com e deixe o Ollama aberto "
                      "(ou rode 'ollama serve'); sem ele, use --mock para testar")]
    checks = [Check("IA local", f"Ollama em {host}", OK, f"{len(models)} modelo(s)")]
    base = {m.split(":")[0] for m in models}
    present = model in models or (":" not in model and model in base) or f"{model}:latest" in models
    checks.append(Check("IA local", f"modelo {model}", OK if present else FALTA,
                        "" if present else f"disponíveis: {', '.join(models[:5])}",
                        f"ollama pull {model}"))
    return checks


def check_optional() -> List[Check]:
    checks = []
    for area, mod, label, fix in [
        ("Transcrição", "faster_whisper", "faster-whisper", "pip install -r requirements-audio.txt"),
        ("Triangulação", "bertopic", "bertopic", "pip install -r requirements-topicos.txt"),
        ("Triangulação", "sentence_transformers", "sentence-transformers",
         "pip install -r requirements-topicos.txt"),
        ("MCP", "mcp", "mcp (servidor para o Claude)", "pip install -r requirements-mcp.txt"),
        ("Anonimização", "spacy", "spaCy (opcional, reconhece nomes)",
         "pip install spacy && python -m spacy download pt_core_news_lg"),
    ]:
        ver = _module(mod)
        checks.append(Check(area, label, OK if ver else AVISO, ver or "não instalado (opcional)", fix))
    if _module("spacy"):
        try:
            import spacy

            found = [m for m in ("pt_core_news_lg", "pt_core_news_md", "pt_core_news_sm")
                     if spacy.util.is_package(m)]
        except Exception:
            found = []
        checks.append(Check("Anonimização", "modelo spaCy português", OK if found else AVISO,
                            ", ".join(found) or "nenhum", "python -m spacy download pt_core_news_lg"))
    return checks


def check_disk(path: str = ".") -> List[Check]:
    free_gb = shutil.disk_usage(Path(path).resolve()).free / 1e9
    status = OK if free_gb >= 10 else AVISO
    return [Check("Sistema", "espaço livre", status, f"{free_gb:.0f} GB",
                  "os modelos ocupam ~5 GB (Ollama) + ~1 GB (Whisper/BERTopic)")]


def run_all(model: Optional[str] = None, skip_ollama: bool = False) -> List[Check]:
    if model is None:
        from llm_interpreter import DEFAULT_MODEL

        model = DEFAULT_MODEL
    checks = check_python() + check_r()
    if not skip_ollama:
        checks += check_ollama(model)
    return checks + check_optional() + check_disk()


def format_report(checks: List[Check]) -> str:
    lines = []
    area = None
    for c in checks:
        if c.area != area:
            area = c.area
            lines.append(f"\n{area}")
        detail = f" — {c.detail}" if c.detail else ""
        lines.append(f"  {ICON[c.status]} {c.item}{detail}")
        if c.status != OK and c.fix:
            lines.append(f"      → {c.fix}")
    missing = [c for c in checks if c.status == FALTA and c.essential]
    optional = [c for c in checks if c.status == FALTA and not c.essential]
    lines.append("")
    if missing:
        lines.append(f"✘ Faltam {len(missing)} item(ns) essencial(is) para a CHD. Veja as setas acima.")
    elif optional:
        lines.append("✔ A CHD funciona. Para a IA real, resolva os itens marcados (ou use --mock).")
    else:
        lines.append("✔ Tudo pronto.")
    return "\n".join(lines)
