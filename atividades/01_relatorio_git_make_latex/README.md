# Atividade 01 — Relatório em LaTeX sobre Git, Make e LaTeX

Relatório curto sobre como Git, Make e LaTeX se combinam para tornar um resultado reprodutível,
com referência bibliográfica em BibTeX.

| Arquivo | O que é |
|---------|---------|
| `relatorio.tex` | texto do relatório |
| `referencias.bib` | bibliografia (BibTeX) |
| `Makefile` | compila o relatório (`pdflatex` + `bibtex`) |

## Compilar

```bash
make          # gera relatorio.pdf
make clean    # remove os arquivos auxiliares
```
