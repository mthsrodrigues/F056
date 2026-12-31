# Atividade 02 — C++, Make, jobs paralelos e expressões regulares

Dois exercícios independentes.

## `ex1_jobs/` — C++, Makefile e execução paralela

| Arquivo | O que é |
|---------|---------|
| `hello.cpp` | recebe um número na linha de comando e imprime `Hello world <número>` |
| `Makefile` | alvos `all` e `clean` |
| `run_jobs.sh` | dispara 10 execuções em paralelo em Bash, cada uma com saída em `output_N.txt` |
| `run_jobs.py` | o mesmo em Python, com `multiprocessing` |

```bash
cd ex1_jobs
make
./hello 7           # Hello world 7
bash run_jobs.sh    # ou: python3 run_jobs.py
```

## `ex2_luminosidade/` — luminosidade integrada

`luminosidade.py` lê o `brilcalc.log` (Run2023D) com uma expressão regular e imprime a luminosidade
integrada registrada, em fb⁻¹.

```bash
cd ex2_luminosidade
python3 luminosidade.py
```
