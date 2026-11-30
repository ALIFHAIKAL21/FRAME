import os
import shutil
import pathlib
import torch

root = pathlib.Path(r"c:\Ngoding\xau_deep_sniper")
out_dir = root / "deploy" / "xau_vps_light"

if out_dir.exists():
    shutil.rmtree(out_dir)

out_dir.mkdir(parents=True, exist_ok=True)

# 1. Copy src/
print("1. Copying src/...")
shutil.copytree(root / "src", out_dir / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

# 2. Extract and save ultra-lightweight LoRA weights for Fold 4
print("2. Extracting lightweight 13MB LoRA weights...")
full_ckpt_path = root / "checkpoints" / "pwf_cv_2018" / "moment_fold4.pt"
full_ckpt = torch.load(full_ckpt_path, map_location="cpu", weights_only=False)
sd = full_ckpt.get("model_state_dict", full_ckpt)
lora_only = {k: v for k, v in sd.items() if "lora" in k or "head" in k or "patch_embed" in k}

light_ckpt = {
    "model_state_dict": lora_only,
    "composite_score": full_ckpt.get("composite_score", 0.0),
    "config": full_ckpt.get("config", {})
}

for folder_name in ["pwf_cv_2018", "pwf_cv"]:
    ckpt_dir = out_dir / "checkpoints" / folder_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(light_ckpt, ckpt_dir / "moment_fold4.pt")
    # Copy Mamba (1.2 MB)
    shutil.copy2(root / "checkpoints" / "pwf_cv_2018" / "mamba_fold4.pt", ckpt_dir / "mamba_fold4.pt")

# 3. Copy data
print("3. Copying data...")
data_raw = out_dir / "data" / "raw"
data_raw.mkdir(parents=True, exist_ok=True)
shutil.copy2(root / "data" / "live_agent_config.json", out_dir / "data" / "live_agent_config.json")
if (root / "data" / "raw" / "high_impact_calendar.csv").exists():
    shutil.copy2(root / "data" / "raw" / "high_impact_calendar.csv", data_raw / "high_impact_calendar.csv")

# 4. Copy scripts/train_moment_15ch_pretrained.py
print("4. Copying scripts...")
scripts_dir = out_dir / "scripts"
scripts_dir.mkdir(parents=True, exist_ok=True)
shutil.copy2(root / "scripts" / "train_moment_15ch_pretrained.py", scripts_dir / "train_moment_15ch_pretrained.py")

# 5. Installer BAT
bat_install = """@echo off
title XAU_DEEP_SNIPER - Dependency Installer
echo ========================================================
echo Installing Python Dependencies for XAU_DEEP_SNIPER...
echo ========================================================

python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install MetaTrader5 pandas numpy scipy PySide6 einops safetensors requests transformers huggingface_hub

echo.
echo ========================================================
echo Pre-caching MOMENT Foundation Backbone via Datacenter Fast Network...
echo ========================================================
python -c "from huggingface_hub import snapshot_download; print('Downloading MOMENT-1-large backbone...'); snapshot_download('AutonLab/MOMENT-1-large'); print('Backbone ready!')"

echo.
echo ========================================================
echo Setup Complete! You can now run RUN_24_7.bat
echo ========================================================
pause
"""
(out_dir / "install_dependencies.bat").write_text(bat_install, encoding="utf-8")

# 6. Runner BAT
bat_run = """@echo off
title FLOWDEV FRAME - XAU/USD 24/7 Autonomous Trader
color 0A
cd /d %~dp0

echo ======================================================================
echo FLOWDEV FRAME - Dedicated Deep Learning System for XAU/USD M30
echo Model 4 (PWF-CV 2018-2026 Fold 4 Dual-Brain MOMENT + MicroBiMamba)
echo Running Headless 24/7 Engine on Windows Cloud VPS...
echo ======================================================================

set PYTHONPATH=%~dp0
python -m src.frame.live.headless_runner

echo.
echo [!] Bot engine terminated. Press any key to restart or exit.
pause
"""
(out_dir / "RUN_24_7.bat").write_text(bat_run, encoding="utf-8")

# 7. Zip it
zip_path = root / "deploy" / "xau_vps_light.zip"
if zip_path.exists():
    zip_path.unlink()

print("7. Zipping ultra-lightweight bundle...")
shutil.make_archive(str(root / "deploy" / "xau_vps_light"), "zip", str(out_dir))

final_size_mb = os.path.getsize(str(zip_path)) / 1e6
print(f"\n[SUCCESS] xau_vps_light.zip ready!")
print(f"Final Size: {final_size_mb:.2f} MB")
