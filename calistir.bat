@echo off
chcp 65001 >nul
setlocal

set "PROJECT_DIR=%~dp0"
if exist "%PROJECT_DIR%.venv\Scripts\python.exe" (
    set "PYTHON_EXE=%PROJECT_DIR%.venv\Scripts\python.exe"
) else if exist "C:\Users\Musta\AppData\Local\Python\pythoncore-3.14-64\python.exe" (
    set "PYTHON_EXE=C:\Users\Musta\AppData\Local\Python\pythoncore-3.14-64\python.exe"
) else (
    set "PYTHON_EXE=python"
)

echo ============================================================================
echo   TURKCE DIYALOG AJANI — 3 MODELLI DERIN OGRENME PROJESI
echo   Model A: TF-IDF Baseline ^| Model B: Seq2Seq ^| Model C: Turkish-GPT2 LoRA
echo ============================================================================
echo   Aktif Python: %PYTHON_EXE%
echo ----------------------------------------------------------------------------
echo 1. Model A ve Model B Surecini Calistir (On Isleme + BPE + Egitim + Test)
echo 2. Model C (Turkish-GPT2-Medium LoRA) Ana Egitimini Baslat (train_gpt2.py)
echo 3. 3 Modelli Nihai Test Karsilastirmasi ve Hata Analizi (evaluate_gpt2.py)
echo 4. Model C Explainable AI (XAI) Dikkat Isi Haritalarini Uret (xai_gpt2.py)
echo 5. 3 Modelli Canli Sohbeti Baslat (inference.py --model compare)
echo 6. 3 Modelli Ornek Sorularla Hizli Demo Testi (inference.py --demo)
echo ============================================================================
set /p secim="Seciminiz (1/2/3/4/5/6): "

if "%secim%"=="1" (
    "%PYTHON_EXE%" -u src/preprocessing.py
    "%PYTHON_EXE%" -u src/train.py --model all
    "%PYTHON_EXE%" -u src/evaluate.py --model all
    pause
) else if "%secim%"=="2" (
    "%PYTHON_EXE%" -u src/train_gpt2.py --exp_name gpt2_main --epochs 4 --lr 2e-4 --lora_r 16 --lora_alpha 32 --lora_dropout 0.1
    pause
) else if "%secim%"=="3" (
    "%PYTHON_EXE%" -u src/evaluate_gpt2.py --exp_name eval_lora_beam4_rep1.2 --num_beams 4 --repetition_penalty 1.2 --save_main_artifacts True
    pause
) else if "%secim%"=="4" (
    "%PYTHON_EXE%" -u src/xai_gpt2.py --num_samples 4 --num_beams 4 --repetition_penalty 1.2
    pause
) else if "%secim%"=="5" (
    "%PYTHON_EXE%" src/inference.py --model compare
    pause
) else if "%secim%"=="6" (
    "%PYTHON_EXE%" src/inference.py --demo
    pause
) else (
    echo Gecersiz secim!
    pause
)
