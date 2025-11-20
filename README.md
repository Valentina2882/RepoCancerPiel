# 🏥 Sistema de Clasificación de Cáncer de Piel

Sistema completo de clasificación de lesiones de piel utilizando Deep Learning con Soft-Attention.

## 📁 Estructura del Proyecto

```
├── scripts/          # Scripts principales del sistema
├── models/           # Modelos entrenados (irv2_final_best.h5)
├── docs/             # Documentación completa
├── data/             # Datos (raw y processed)
├── evaluation/       # Resultados de evaluación
├── training/         # Logs y datos de entrenamiento
└── requirements.txt  # Dependencias
```

## 🚀 Inicio Rápido

### 1. Instalar dependencias
```bash
pip install -r requirements.txt
```

### 2. Preparar datos
```bash
python scripts/main.py --prepare-data
```

### 3. Entrenar modelo
```bash
python scripts/main.py --train --model-arch irv2 --use-attention --epochs 30 --freeze-base --use-class-weights
```

### 4. Lanzar interfaz
```bash
# Opción 1: Script batch
run.bat predict

# Opción 2: Python directo
python scripts/main.py --launch-all --model-path models/irv2_final_best.h5
```

Luego abre: **http://127.0.0.1:7860**

## 📊 Modelo Final

- **Modelo:** `models/irv2_final_best.h5`
- **Accuracy:** 77.78%
- **AUC:** 96.42%
- **Arquitectura:** InceptionResNetV2 + Soft-Attention

## 📚 Documentación

Ver carpeta `docs/` para documentación completa:
- `README_ES.md` - Documentación principal en español
- `COMPARACION_MODELOS.md` - Comparación de arquitecturas
- `ESTRUCTURA_PROYECTO.md` - Estructura detallada
- `FIXES.md` - Correcciones aplicadas

## 🎯 Comandos Principales

```bash
# Preparar datos
python scripts/main.py --prepare-data

# Entrenar
python scripts/main.py --train --model-arch irv2 --use-attention --epochs 30

# Evaluar
python scripts/main.py --evaluate --model-path models/irv2_final_best.h5

# Interfaz completa
python scripts/main.py --launch-all --model-path models/irv2_final_best.h5

# Solo chatbot
python scripts/main.py --chatbot
```

## ⚕️ Descargo de Responsabilidad

Este sistema es solo para fines educativos y de investigación.
No reemplaza el diagnóstico médico profesional.

## 📄 Referencias

- **Paper:** [Soft-Attention Improves Skin Cancer Classification Performance](https://arxiv.org/abs/2105.03358)
- **Dataset:** [HAM10000](https://www.nature.com/articles/sdata2018161)
