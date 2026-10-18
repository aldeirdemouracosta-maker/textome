"""
Testes da anonimização e do diagnóstico do ambiente.
"""
from __future__ import annotations

import csv
import io
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

import cli
from anonimizacao import Anonymizer, Entry, deanonymize, load_entries
from corpus import Document, parse_corpus
from limpeza import clean_text
from verificacao import AVISO, FALTA, OK, Check, check_ollama, format_report, run_all


def test_lista_com_variantes_e_categorias():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "nomes.txt"
        p.write_text("# participantes\nMaria da Silva|Maria|Dona Maria\nLOCAL;Vila Esperança\n"
                     "instituição;UBS Jardim\nxyz;Coisa\n\n", encoding="utf-8")
        e = load_entries(p)
    assert [(x.category, x.original, x.aliases) for x in e] == [
        ("PESSOA", "Maria da Silva", ("Maria", "Dona Maria")),
        ("LOCAL", "Vila Esperança", ()),
        ("INSTITUICAO", "UBS Jardim", ()),
        ("OUTRO", "Coisa", ()),
    ]
    print("OK test_lista_com_variantes_e_categorias")


def test_marcadores_estaveis_e_reversiveis():
    a = Anonymizer([Entry("PESSOA", "Maria da Silva", ("Maria", "Dona Maria")),
                    Entry("PESSOA", "João"), Entry("LOCAL", "Vila Esperança")])
    t = ("Maria da Silva mora na vila esperança. A Dona Maria e o João foram ao posto. "
         "Depois MARIA voltou com joão.")
    out = a.anonymize_text(t)
    assert out == ("PESSOA_1 mora na LOCAL_1. A PESSOA_1 e o PESSOA_2 foram ao posto. "
                   "Depois PESSOA_1 voltou com PESSOA_2.")
    assert a.report.mapping == {"PESSOA_1": "Maria da Silva", "LOCAL_1": "Vila Esperança",
                                "PESSOA_2": "João"}
    assert deanonymize("PESSOA_2 falou", a.report.mapping) == "João falou"
    assert "Mariana" in a.anonymize_text("Mariana chegou"), "não troca parte de outra palavra"
    print("OK test_marcadores_estaveis_e_reversiveis")


def test_padroes_de_dados_pessoais():
    a = Anonymizer()
    t = ("Ligue (11) 98765-4321, 21 3456-7890 ou 98765-4321. ana.souza@uol.com.br, "
         "CPF 123.456.789-09, CNPJ 12.345.678/0001-90, CEP 01310-100, site www.exemplo.org. "
         "Entre 2010-2020 e em 1998 havia 300 famílias.")
    out = a.anonymize_text(t)
    for raw in ("98765-4321", "3456-7890", "ana.souza", "123.456", "12.345.678", "01310", "exemplo.org"):
        assert raw not in out, (raw, out)
    assert "2010-2020" in out and "1998" in out and "300 famílias" in out, "anos e números ficam"
    assert a.report.replacements == {"TELEFONE": 3, "EMAIL": 1, "CPF": 1, "CNPJ": 1, "CEP": 1, "URL": 1}
    print("OK test_padroes_de_dados_pessoais")


def test_candidatos_para_revisao_e_cabecalhos():
    a = Anonymizer([Entry("PESSOA", "Maria")])
    docs = parse_corpus("**** *suj_maria *sexo_f\nFalei com Maria e com o Joaquim. Deus ajuda. "
                        "Fomos ao SUS na Rua Augusta.\n")
    out = a.anonymize_documents(docs)
    assert out[0].text.startswith("Falei com PESSOA_1")
    assert {"Joaquim", "Rua", "Augusta"} <= set(a.report.candidates)
    assert "Deus" not in a.report.candidates and "SUS" not in a.report.candidates
    assert "Falei" not in a.report.candidates, "início de frase não é candidato"
    assert any("suj_maria" in w for w in a.report.header_warnings)
    print("OK test_candidatos_para_revisao_e_cabecalhos")


def test_marcadores_sobrevivem_a_limpeza():
    a = Anonymizer([Entry("PESSOA", "Maria")])
    texto = clean_text(a.anonymize_text('A "Maria" disse-me: ligue (11) 98765-4321.'))
    assert texto == "A PESSOA_1 disse me: ligue TELEFONE_1.", texto
    print("OK test_marcadores_sobrevivem_a_limpeza")


def test_spacy_opcional_com_pipeline_injetado():
    try:
        import spacy
    except ImportError:
        print("  (spaCy ausente: reconhecimento automático não testado)")
        return
    nlp = spacy.blank("pt")
    ruler = nlp.add_pipe("entity_ruler")
    ruler.add_patterns([{"label": "PER", "pattern": "Joaquim"}, {"label": "LOC", "pattern": "Recife"}])
    a = Anonymizer()
    a._nlp = nlp
    assert a.anonymize_text("O Joaquim mudou para Recife.") == "O PESSOA_1 mudou para LOCAL_1."
    print("OK test_spacy_opcional_com_pipeline_injetado")


def test_comando_anonimizar():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "ent.txt").write_text("**** *suj_01\nMaria falou com o João. Tel 98765-4321.\n",
                                     encoding="utf-8")
        (tmp / "nomes.txt").write_text("Maria\nJoão\n", encoding="utf-8")
        buf = io.StringIO()
        with redirect_stdout(buf):
            assert cli.main(["anonimizar", str(tmp / "ent.txt"), "--nomes", str(tmp / "nomes.txt"),
                             "--saida", str(tmp / "anon")]) == 0
        assert (tmp / "anon" / "ent_anon.txt").read_text(encoding="utf-8") == \
            "**** *suj_01\nPESSOA_1 falou com o PESSOA_2. Tel TELEFONE_1.\n"
        with (tmp / "anon" / "tabela_anonimizacao.csv").open(encoding="utf-8-sig") as fh:
            rows = list(csv.reader(fh, delimiter=";"))
        assert rows[0] == ["marcador", "original"] and ["PESSOA_2", "João"] in rows
        assert "NÃO compartilhe" in buf.getvalue()
    print("OK test_comando_anonimizar")


def test_diagnostico():
    falta = check_ollama("qwen2.5:7b", lister=lambda: [])
    assert falta[0].status == FALTA and "ollama" in falta[0].fix.lower()
    ok = check_ollama("qwen2.5:7b", lister=lambda: ["qwen2.5:7b", "llama3.1:8b"])
    assert [c.status for c in ok] == [OK, OK]
    sem_modelo = check_ollama("qwen2.5:7b", lister=lambda: ["llama3.1:8b"])
    assert sem_modelo[1].status == FALTA and sem_modelo[1].fix == "ollama pull qwen2.5:7b"
    assert check_ollama("llama3.1", lister=lambda: ["llama3.1:latest"])[1].status == OK

    report = format_report([Check("R", "rainette", FALTA, "", 'install.packages("rainette")', True),
                            Check("MCP", "mcp", AVISO, "não instalado", "pip install …")])
    assert "✘ rainette" in report and "Faltam 1 item(ns) essencial(is)" in report
    assert "✔ Tudo pronto." in format_report([Check("Python", "x", OK)])

    checks = run_all(skip_ollama=True)  # roda de verdade no ambiente atual
    areas = {c.area for c in checks}
    assert {"Python", "R", "Sistema"} <= areas and "IA local" not in areas
    with redirect_stdout(io.StringIO()):
        code = cli.main(["verificar", "--sem-ollama"])
    assert code in (0, 1)
    print("OK test_diagnostico")


if __name__ == "__main__":
    test_lista_com_variantes_e_categorias()
    test_marcadores_estaveis_e_reversiveis()
    test_padroes_de_dados_pessoais()
    test_candidatos_para_revisao_e_cabecalhos()
    test_marcadores_sobrevivem_a_limpeza()
    test_spacy_opcional_com_pipeline_injetado()
    test_comando_anonimizar()
    test_diagnostico()
    print("\n=== ANONIMIZAÇÃO E DIAGNÓSTICO OK ===")
