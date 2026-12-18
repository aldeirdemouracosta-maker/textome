"""
Teste de TODOS os botões e funções do app Streamlit (app.py), com o rainette
simulado e a IA em modo mock. Cada cenário abre o app do zero, como um usuário.

    python test_app.py
"""
from __future__ import annotations

import os
import re
import sys
import tempfile
import types
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))

from streamlit.testing.v1 import AppTest  # noqa: E402

import triangulacao  # noqa: E402
from test_analises import matrix_from_texts  # noqa: E402

CHAMADAS: list = []  # kwargs de cada bridge.run, para conferir o que o app passa ao R

TEMAS = [("saúde", "hospita"), ("educação", "escola"), ("educação", "ensino"),
         ("segurança", "violência"), ("ambiente", "ambiente"), ("renda", "renda")]


class FakeBridge:
    """Imita RainetteBridge: agrupa por tema e respeita k."""

    sem_classe = False

    def run(self, texts, k=5, **kwargs):
        CHAMADAS.append({"k": k, **kwargs})
        self.texts = texts
        temas = []
        for t in texts:
            low = t.lower()
            tema = next((nome for nome, chave in TEMAS if chave in low), "outros")
            temas.append(tema)
        ordem = sorted(set(temas))
        self.groups = [1 + ordem.index(t) % k for t in temas]
        if FakeBridge.sem_classe:  # aproveitamento baixo: metade sem classe
            self.groups = [g if i % 2 == 0 else 0 for i, g in enumerate(self.groups)]
        ids = sorted({g for g in self.groups if g})
        return {cid: {"forms": [(f"forma{cid}", 10.0 - cid)],
                      "segments": [t for t, g in zip(texts, self.groups) if g == cid][:3]}
                for cid in ids}

    def get_group_sizes(self):
        sizes = {}
        for g in self.groups:
            if g:
                sizes[g] = sizes.get(g, 0) + 1
        return sizes

    def get_segments(self):
        return list(zip(self.texts, self.groups))

    def versions(self):
        return {"R": "4.5.1", "rainette": "0.3.1", "quanteda": "4.1.0"}

    def get_matrix(self):
        return matrix_from_texts(self.texts, self.groups)

    def save_dendrogram(self, path):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(3, 2))
        ax.plot([0, 1], [1, 0])
        fig.savefig(path)
        plt.close(fig)
        return None


fake_module = types.ModuleType("rainette_bridge")
fake_module.RainetteBridge = FakeBridge
sys.modules["rainette_bridge"] = fake_module

_cwd = tempfile.mkdtemp(prefix="textome_app_")  # cache SQLite isolado
os.chdir(_cwd)


# ------------------------------------------------------------------ ajudantes
def novo() -> AppTest:
    FakeBridge.sem_classe = False
    at = AppTest.from_file(str(RAIZ / "app.py"), default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    return at


def por_rotulo(lista, rotulo):
    for w in lista:
        if w.label == rotulo:
            return w
    raise AssertionError(f"controle não encontrado: {rotulo!r}; há {[w.label for w in lista]}")


def clicar(at, rotulo):
    por_rotulo(at.button, rotulo).click()
    at.run()
    assert not at.exception, at.exception
    return at


def marcar(at, rotulo, valor=True):
    cb = por_rotulo(at.checkbox, rotulo)
    cb.check() if valor else cb.uncheck()


def textos(at, tipo):
    return [e.value for e in getattr(at, tipo)]


def mock(at):
    marcar(at, "Modo mock (sem Ollama)")


def downloads(at):
    return [d.label for d in at.get("download_button")]


def rodar(at):
    return clicar(at, "▶ Executar análise")


# ------------------------------------------------------------------ cenários
def test_tela_inicial():
    at = novo()
    botoes = [b.label for b in at.button]
    for rot in ("▶ Executar análise", "🌐 Só traduzir o corpus", "🧹 Limpar expiradas",
                "🗑️ Limpar todo o cache"):
        assert rot in botoes, rot
    assert botoes[0] == "▶ Executar análise", "ação principal no topo da barra"
    assert any("Como começar" in m for m in textos(at, "markdown"))
    assert por_rotulo(at.number_input, "Semente (reprodutibilidade)").value == 42
    print("OK tela inicial: botões no lugar, ação principal no topo")


def test_limpar_cache():
    at = novo()
    mock(at)
    clicar(at, "🌐 Só traduzir o corpus")
    clicar(at, "🧹 Limpar expiradas")
    assert any("expiradas removidas" in s for s in textos(at, "success"))
    clicar(at, "🗑️ Limpar todo o cache")
    assert any("tradução(ões) removidas" in s for s in textos(at, "success"))
    print("OK limpar expiradas e limpar todo o cache (interpretações + traduções)")


def test_so_traduzir():
    at = novo()
    marcar(at, "Traduzir textos para português", False)
    clicar(at, "🌐 Só traduzir o corpus")
    assert any("Ative **Traduzir" in w for w in textos(at, "warning")), "aviso com tradução desligada"
    marcar(at, "Traduzir textos para português", True)
    mock(at)
    clicar(at, "🌐 Só traduzir o corpus")
    assert "🌐 Tradução para português" in textos(at, "subheader")
    assert "⬇️ Baixar corpus em português (formato IRaMuTeQ)" in downloads(at)
    print("OK só traduzir: aviso quando desligado, painel e download quando ligado")


def test_upload_multilingue_e_limpeza():
    at = novo()
    mock(at)
    corpus = ("**** *suj_01 *grupo_a\nOs hospitais estão lotados e a fila é longa.\n"
              "**** *suj_02 *grupo_b\nThe hospitals are full and the waiting lists are long.\n"
              "**** *suj_03 *grupo_a\nA escola pública precisa de mais professores.\n"
              "**** *suj_04 *grupo_b\nLa escuela no tiene profesores suficientes para todos.\n")
    at.file_uploader[0].upload("entrevistas.txt", corpus.encode("utf-8"), "text/plain")
    at.run()
    marcar(at, "Usar corpus de demonstração", False)
    por_rotulo(at.text_area, "Expressões compostas (uma por linha)").input("escola pública")
    rodar(at)
    assert any("Arquivo carregado: 4 documento(s)" in s for s in textos(at, "success"))
    final = [c.value for c in at.code if "**** *suj_01" in c.value]
    assert final and "*lang_pt" in final[0] and "*lang_en" in final[0]
    assert "escola_pública" in final[0], "expressão composta aplicada"
    print("OK upload .txt multilíngue: tradução, variáveis e expressões compostas no corpus final")


def test_analise_completa_e_metodo():
    at = novo()
    mock(at)
    por_rotulo(at.slider, "Número de classes (k)").set_value(4)
    por_rotulo(at.number_input, "Semente (reprodutibilidade)").set_value(7)
    por_rotulo(at.text_area, "Palavras a ignorar na CHD (uma por linha)").input("Gente\ncoisa")
    rodar(at)
    ultimo = CHAMADAS[-1]
    assert ultimo["k"] == 4 and ultimo["seed"] == 7
    assert ultimo["extra_stopwords"] == ["gente", "coisa"], "palavras a ignorar chegam ao R"
    assert "📈 Análises complementares" in textos(at, "subheader")
    assert "⬇️ Baixar relatório Word (.docx)" in downloads(at)
    abas = [t.label for t in at.tabs]
    for titulo in ("Dendrograma", "Distribuição", "Análise de similitude", "Nuvem"):
        assert any(titulo in a for a in abas), (titulo, abas)
    metodo = [c.value for c in at.code if "Classificação Hierárquica Descendente" in c.value]
    assert metodo and "semente 7" in metodo[0] and "k = 4" in metodo[0]
    assert "de 0 documento" not in metodo[0], "não citar tradução de zero documentos"
    assert "R 4.5.1, rainette 0.3.1, quanteda 4.1.0" in metodo[0], "versões no método"
    assert any("Camargo, B. V., & Justo" in m for m in textos(at, "markdown")), "referências"
    assert len(at.metric) >= 5
    print("OK análise completa: k, semente e palavras ignoradas passados; figuras, Word e texto de método")


def test_interpretacao_aprofundada_aparece():
    at = novo()
    mock(at)
    marcar(at, "Interpretação aprofundada")
    rodar(at)
    assert any("Interpretação aprofundada" in m for m in textos(at, "markdown")), \
        "o texto aprofundado precisa aparecer no cartão da classe"
    print("OK interpretação aprofundada aparece no cartão")


def test_tudo_desligado():
    at = novo()
    marcar(at, "Traduzir textos para português", False)
    marcar(at, "Limpar segundo as regras do IRaMuTeQ", False)
    marcar(at, "Interpretar classes com LLM", False)
    marcar(at, "AFC, similitude, nuvem e relatório Word", False)
    rodar(at)
    subs = textos(at, "subheader")
    assert "🌐 Tradução para português" not in subs and "📈 Análises complementares" not in subs
    assert "Comparar duas classes" not in subs, "sem IA, sem comparação"
    ia = por_rotulo(at.button, "🤖 IA também classifica (às cegas)")
    assert ia.disabled, "botão da IA desabilitado sem LLM"
    assert "Resultados da classificação" in textos(at, "header")
    print("OK opções desligadas: só a CHD roda; botões da IA desabilitados")


def test_triangulacao():
    original = triangulacao.run_bertopic
    triangulacao.run_bertopic = lambda texts, n_topics=None, **kw: (
        [i % (n_topics or 3) for i in range(len(texts))], {0: ["a"], 1: ["b"], 2: ["c"]})
    try:
        at = novo()
        mock(at)
        marcar(at, "Triangular com BERTopic")
        rodar(at)
        assert any("Triangulação" in t.label for t in at.tabs), [t.label for t in at.tabs]
    finally:
        triangulacao.run_bertopic = original
    print("OK triangulação com BERTopic gera a aba")


def test_aproveitamento_baixo_avisa():
    at = novo()
    mock(at)
    FakeBridge.sem_classe = True
    rodar(at)
    assert any("abaixo dos 75%" in w for w in textos(at, "warning"))
    print("OK aviso de aproveitamento abaixo de 75%")


def test_validacao_completa():
    at = novo()
    mock(at)
    por_rotulo(at.slider, "Número de classes (k)").set_value(4)
    rodar(at)
    v = at.session_state["validation"]
    n10 = len(v.items)
    por_rotulo(at.number_input, "Segmentos sorteados por classe").set_value(3)
    at.run()
    assert len(at.session_state["validation"].items) < n10, "novo tamanho sorteia de novo"
    v = at.session_state["validation"]
    ids = [d.class_id for d in v.names]
    at.text_input(key=f"val_nome_{ids[0]}").input("Nome revisado")
    at.text_input(key=f"val_nome_{ids[1]}").input("-")
    clicar(at, "Salvar nomes")
    decisoes = [d.decision for d in at.session_state["validation"].names]
    assert decisoes[0] == "editado" and decisoes[1] == "rejeitado"
    for it in at.session_state["validation"].items:
        at.selectbox(key=f"val_item_{it.item_id}").set_value(it.chd_class)
    clicar(at, "Salvar atribuições")
    clicar(at, "🤖 IA também classifica (às cegas)")
    kappas = [m.label for m in at.metric if m.label.startswith("κ")]
    assert kappas == ["κ pesquisador × CHD", "κ IA × CHD", "κ pesquisador × IA"], kappas
    assert por_rotulo(at.metric, "κ pesquisador × CHD").value == "1.00"
    assert {"⬇️ validacao.docx", "⬇️ validacao.json"} <= set(downloads(at))
    # depois de responder, mudar o tamanho não apaga as respostas
    por_rotulo(at.number_input, "Segmentos sorteados por classe").set_value(5)
    at.run()
    assert any(it.human is not None for it in at.session_state["validation"].items)
    print("OK validação: tamanho da amostra, editar/rejeitar nomes, atribuições, IA, κ e downloads")


def test_comparar():
    at = novo()
    mock(at)
    rodar(at)
    at.selectbox(key="cmp_b").set_value(at.selectbox(key="cmp_a").value)
    clicar(at, "Comparar")
    assert any("duas classes diferentes" in w for w in textos(at, "warning"))
    ids = at.selectbox(key="cmp_a").options
    at.selectbox(key="cmp_b").set_value(int(ids[1]) if str(ids[1]).isdigit() else ids[1])
    clicar(at, "Comparar")
    assert at.session_state["comparison"][2], "texto da comparação"
    at.run()  # outra interação: o resultado continua na tela
    assert any("sugestão da IA" in m and "×" in m for m in textos(at, "markdown"))
    print("OK comparar: avisa classes iguais; resultado persiste")


def test_corpus_vazio_e_sem_arquivo():
    at = novo()
    marcar(at, "Usar corpus de demonstração", False)
    rodar(at)
    assert any("Envie um arquivo" in w for w in textos(at, "warning"))
    at.file_uploader[0].upload("vazio.txt", b"   \n", "text/plain")
    at.run()
    marcar(at, "Usar corpus de demonstração", False)
    rodar(at)
    assert any("vazio" in e for e in textos(at, "error"))
    print("OK sem arquivo e arquivo vazio: mensagens claras")


if __name__ == "__main__":
    testes = [v for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]
    for t in testes:
        t()
    print(f"\n=== APP: {len(testes)} CENÁRIOS OK ===")
