# Atividade 05 — Interface entre C++, ROOT e Python

Repete a atividade 04 em duas linguagens: gera 1000 números gaussianos numa `TTree` e depois lê a
árvore, faz o histograma e o ajuste gaussiano.

| Arquivo | O que é |
|---------|---------|
| `generate.cpp`, `plot_and_fit.cpp` | versão em C++ compilado (usa `root-config`) |
| `generate.py`, `plot_and_fit.py` | versão em PyROOT |
| `Makefile` | compila as versões em C++ |
| `data_cpp.root`, `data_pyroot.root` | dados gerados por cada versão |
| `fit_cpp.png`, `fit_pyroot.png` | resultado do ajuste de cada versão |

```bash
# C++
make
./generate && ./plot_and_fit

# PyROOT
python3 generate.py && python3 plot_and_fit.py
```
