"""
O app de ponta a ponta com o R e o rainette REAIS (só a IA em modo mock):
executa a análise no corpus de demonstração, abre as análises, a validação e a
comparação, e confere que nada quebra.

  python exemplos/teste_app_r_real.py
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
os.chdir(tempfile.mkdtemp(prefix="textome_r_"))  # cache isolado

from streamlit.testing.v1 import AppTest  # noqa: E402

at = AppTest.from_file(str(RAIZ / "app.py"), default_timeout=600).run()
next(c for c in at.checkbox if c.label == "Modo mock (sem Ollama)").check()
next(s for s in at.slider if s.label == "Número de classes (k)").set_value(4)
next(b for b in at.button if b.label == "▶ Executar análise").click()
at.run()

assert not at.exception, at.exception
erros = [e.value for e in at.error]
assert not erros, erros
classes = at.session_state["classes"]
sizes = at.session_state["sizes"]
abas = [t.label for t in at.tabs]
print("classes:", {c: sizes.get(c) for c in classes})
print("abas:", abas)
assert len(classes) >= 2
assert any("Dendrograma" in a for a in abas), "dendrograma real do rainette"
assert any("Análise fatorial" in a for a in abas), "AFC"
metodo = [c.value for c in at.code if "rainette" in c.value]
assert metodo, "texto para o método"
import re as _re
assert _re.search(r"R \d+\.\d+\.\d+, rainette \d", metodo[0]), "versões do R e do rainette no método"
print("método:", metodo[0][:160], "…")
v = at.session_state["validation"]
assert v.items, "segmentos para a validação às cegas"
for it in v.items:
    at.selectbox(key=f"val_item_{it.item_id}").set_value(it.chd_class)
next(b for b in at.button if b.label == "Salvar atribuições").click()
at.run()
kappa = next(m for m in at.metric if m.label == "κ pesquisador × CHD").value
print("validação:", len(v.items), "segmentos; κ pesquisador × CHD =", kappa)
assert kappa == "1.00"
avisos = [w.value for w in at.warning]
print("avisos:", avisos or "nenhum")
print("APP COM R REAL OK")
