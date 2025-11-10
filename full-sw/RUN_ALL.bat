@echo off
REM Quick Start - Hiragana Vowel cGAN 28x28
REM Runs all steps: clean dataset -> train -> generate samples

echo ================================================================================
echo HIRAGANA VOWEL cGAN 28x28 - QUICK START
echo ================================================================================
echo.
echo This will:
echo   1. Prepare clean 28x28 dataset from K49
echo   2. Train cGAN model (200 epochs, ~15-20 minutes on RTX 4060)
echo   3. Generate sample images
echo.
echo Press Ctrl+C to cancel, or
pause

echo.
echo ================================================================================
echo STEP 1: PREPARING CLEAN DATASET
echo ================================================================================
python clean_dataset_28x28.py
if errorlevel 1 (
    echo [ERROR] Dataset preparation failed!
    pause
    exit /b 1
)

echo.
echo ================================================================================
echo STEP 2: TRAINING MODEL
echo ================================================================================
python train_hiragana_28x28.py --data_dir ../dataset/hiragana_vowels_28x28 --epochs 200 --batch_size 128 --gpu
if errorlevel 1 (
    echo [ERROR] Training failed!
    pause
    exit /b 1
)

echo.
echo ================================================================================
echo STEP 3: GENERATING SAMPLES
echo ================================================================================
python inference_hiragana_28x28.py --mode all --samples_per_vowel 10 --output final_samples_28x28.png --gpu
if errorlevel 1 (
    echo [ERROR] Generation failed!
    pause
    exit /b 1
)

echo.
echo ================================================================================
echo SUCCESS! ALL STEPS COMPLETE
echo ================================================================================
echo Generated samples: final_samples_28x28.png
echo Model weights: weights_hiragana_28x28/generator_final.pth
echo Training samples: samples_hiragana_28x28/
echo.
echo To generate more:
echo   python inference_hiragana_28x28.py --mode interactive --gpu
echo.
pause
